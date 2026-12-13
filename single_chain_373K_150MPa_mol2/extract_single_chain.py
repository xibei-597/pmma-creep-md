"""Extract one fixed-topology molecule and reconstruct its connected conformation.

The output coordinates are translated by the backbone centroid independently
in each frame. They retain physical rotations, dimensions and thermal motion,
but are NOT a centre-of-mass diffusion trajectory. No MD input is changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import mmap
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.csv as pacsv

ROOT = Path(__file__).resolve().parents[1]


def read_topology(path, molecule):
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        def section(name):
            match = re.search(rb'(?m)^' + name.encode() + rb'(?: #[^\r\n]*)?\r?\n', mm)
            if not match:
                raise ValueError(f'Missing topology section: {name}')
            start = match.end()
            end = re.search(rb'(?m)^[A-Za-z][^\r\n]*\r?$', mm[start:])
            stop = start + end.start() if end else len(mm)
            return mm[start:stop].strip()
        raw = section('Atoms')
        width = len(raw.split(b'\n', 1)[0].split())
        if width not in (7, 10):
            raise ValueError('Expected LAMMPS atom_style full')
        atoms = np.fromstring(raw.decode('ascii'), sep=' ').reshape(-1, width)
        selected = atoms[atoms[:, 1] == molecule, :7]
        selected = selected[np.argsort(selected[:, 0])]
        if not len(selected):
            raise ValueError(f'Molecule {molecule} is absent')
        total_atoms = len(atoms)
        del atoms, raw
        bonds = np.fromstring(section('Bonds').decode('ascii'), sep=' ', dtype=np.int64).reshape(-1, 4)
        ids = selected[:, 0].astype(np.int64)
        a = np.isin(bonds[:, 2], ids)
        b = np.isin(bonds[:, 3], ids)
        if np.any(a != b):
            raise ValueError('Selected molecule has covalent bonds to other molecules')
        bonds = bonds[a & b]
        masses = np.fromstring(section('Masses').decode('ascii'), sep=' ').reshape(-1, 2)
    if len(bonds) != len(ids)-1:
        raise ValueError('This extractor expects an acyclic connected molecule')
    index = {int(v): i for i, v in enumerate(ids)}
    edges = np.array([[index[int(a)], index[int(b)]] for a,b in bonds[:, 2:4]])
    adj = [[] for _ in ids]
    backbone_adj = [[] for _ in ids]
    for (a,b), bond in zip(edges, bonds):
        adj[a].append(b)
        adj[b].append(a)
        if bond[1] == 1:
            backbone_adj[a].append(b)
            backbone_adj[b].append(a)
    ends = [i for i,v in enumerate(backbone_adj) if len(v) == 1]
    if len(ends) != 2 or max(map(len, backbone_adj)) != 2:
        raise ValueError('Bond type 1 is not a single linear backbone')
    order = [min(ends)]
    previous = -1
    while True:
        next_atoms = [i for i in backbone_adj[order[-1]] if i != previous]
        if not next_atoms:
            break
        previous = order[-1]
        order.append(next_atoms[0])
        if len(order) > len(ids):
            raise ValueError('Cycle in backbone')
    if len(order) != sum(bool(v) for v in backbone_adj):
        raise ValueError('Disconnected backbone')
    order = np.array(order, dtype=np.int64)
    seen = set(order.tolist())
    frontier = order.tolist()
    levels = []
    while frontier:
        pairs = []
        for parent in frontier:
            for child in adj[parent]:
                if child not in seen:
                    seen.add(child)
                    pairs.append((parent,child))
        if not pairs:
            break
        levels.append(np.array(pairs, dtype=np.int64))
        frontier = [b for a,b in pairs]
    if len(seen) != len(ids):
        raise ValueError('Disconnected molecular topology')
    return selected, bonds, edges, order, levels, masses, total_atoms


def iter_frames(path):
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        pos = 0
        while pos < len(mm):
            mm.seek(pos)
            if mm.readline().strip() != b'ITEM: TIMESTEP':
                raise ValueError(f'Invalid frame header at {pos}')
            step = int(mm.readline())
            if mm.readline().strip() != b'ITEM: NUMBER OF ATOMS':
                raise ValueError('Missing atom count')
            count = int(mm.readline())
            if mm.readline().strip() != b'ITEM: BOX BOUNDS pp pp pp':
                raise ValueError('Only orthogonal, fully periodic input is supported')
            bounds = np.array([list(map(float, mm.readline().split())) for _ in range(3)])
            names = mm.readline().decode().split()[2:]
            if names != ['id','mol','type','x','y','z']:
                raise ValueError(f'Unexpected columns: {names}')
            start = mm.tell()
            end = mm.find(b'ITEM: TIMESTEP', start)
            if end < 0:
                end = len(mm)
            table = pacsv.read_csv(io.BytesIO(mm[start:end]),
                read_options=pacsv.ReadOptions(column_names=names),
                parse_options=pacsv.ParseOptions(delimiter=' '))
            if table.num_rows != count:
                raise ValueError(f'Incomplete frame at {step}')
            yield step, bounds, table
            pos = end


def write_dump(handle, step, bounds, atoms, coords):
    handle.write(f'ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{len(atoms)}\nITEM: BOX BOUNDS ff ff ff\n')
    for low,high in bounds:
        handle.write(f'{low:.8f} {high:.8f}\n')
    handle.write('ITEM: ATOMS id mol type x y z\n')
    np.savetxt(handle, np.column_stack((atoms[:,:3],coords)), fmt=['%d','%d','%d','%.6f','%.6f','%.6f'])


def write_data(path, atoms, coords, bonds, bounds, masses):
    ids = atoms[:,0].astype(np.int64)
    bonds = bonds[np.isin(bonds[:,2],ids) & np.isin(bonds[:,3],ids)]
    with path.open('w', encoding='ascii', newline='\n') as f:
        f.write('Single molecule for visualization only; centered; static bonds; no force-field coefficients\n\n')
        f.write(f'{len(atoms)} atoms\n{int(atoms[:,2].max())} atom types\n{len(bonds)} bonds\n{int(bonds[:,1].max())} bond types\n\n')
        for name, (low,high) in zip('xyz',bounds):
            f.write(f'{low:.8f} {high:.8f} {name}lo {name}hi\n')
        f.write('\nMasses\n\n')
        np.savetxt(f, masses[masses[:,0] <= atoms[:,2].max()], fmt=['%d','%.6f'])
        f.write('\nAtoms # molecular\n\n')
        np.savetxt(f, np.column_stack((atoms[:,:3],coords)),fmt=['%d','%d','%d','%.6f','%.6f','%.6f'])
        f.write('\nBonds\n\n')
        np.savetxt(f, bonds, fmt='%d')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory',type=Path,default=ROOT/'373Ktensile/creep150mpa2000buyizhen/creep_373K_z_150MPa_dump2000.lammpstrj')
    parser.add_argument('--topology',type=Path,default=ROOT/'373Ktensile/chiyu1ns/equil_373K_1ns.data')
    parser.add_argument('--molecule',type=int,default=2)
    parser.add_argument('--timestep-fs',type=float,default=1.0)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    atoms,bonds,edges,order,levels,masses,total_atoms = read_topology(args.topology,args.molecule)
    ids = atoms[:,0].astype(np.int64)
    print(f'Topology: molecule {args.molecule}; {len(ids)} atoms; {len(order)} backbone atoms; {len(bonds)} bonds',flush=True)
    steps,frames,boxes,centers,metrics = [],[],[],[],[]
    previous = -1
    mi = lambda x, length: x-length*np.rint(x/length)
    for frame,(step,bounds,table) in enumerate(iter_frames(args.trajectory)):
        if step <= previous or table.num_rows != total_atoms:
            raise ValueError('Non-increasing timesteps or mismatched atom count')
        previous = step
        mask = table['mol'].to_numpy() == args.molecule
        chosen = np.column_stack([table[name].to_numpy()[mask] for name in ['id','mol','type','x','y','z']])
        chosen = chosen[np.argsort(chosen[:,0])]
        if chosen.shape != (len(ids),6) or not np.array_equal(chosen[:,:3],atoms[:,:3]):
            raise ValueError(f'Atom IDs, molecule IDs or types changed at step {step}')
        raw = chosen[:,3:6]
        length = bounds[:,1]-bounds[:,0]
        xyz = np.empty_like(raw)
        xyz[order[0]] = raw[order[0]]
        xyz[order[1:]] = raw[order[0]] + np.cumsum(mi(np.diff(raw[order],axis=0),length),axis=0)
        for pairs in levels:
            parents,children = pairs.T
            xyz[children] = xyz[parents]+mi(raw[children]-raw[parents],length)
        expected = mi(raw[edges[:,1]]-raw[edges[:,0]],length)
        residual = np.max(np.abs(xyz[edges[:,1]]-xyz[edges[:,0]]-expected))
        if residual > 1e-7 or not np.isfinite(xyz).all():
            raise ValueError(f'Bond reconstruction failed at {step}: {residual}')
        center = xyz[order].mean(axis=0)
        xyz -= center
        maxbond = np.linalg.norm(expected,axis=1).max()
        bmax = np.linalg.norm(np.diff(xyz[order],axis=0),axis=1).max()
        ree = np.linalg.norm(xyz[order[-1]]-xyz[order[0]])
        metrics.append({'step':step,'time_ps':step*args.timestep_fs/1000,
            'end_to_end_A':float(ree),'max_bond_A':float(maxbond),
            'max_backbone_bond_A':float(bmax),'bond_reconstruction_residual_A':float(residual)})
        steps.append(step)
        frames.append(xyz)
        boxes.append(bounds)
        centers.append(center)
        if frame % 25 == 0:
            print(f'Frame {frame+1}: {metrics[-1]["time_ps"]:.0f} ps; R_ee={ree:.2f} A; max bond={maxbond:.3f} A; elapsed={time.monotonic()-started:.1f}s',flush=True)
    coords = np.stack(frames)
    bounds = np.column_stack((coords.min(axis=(0,1))-5,coords.max(axis=(0,1))+5))
    for label,indices in [('all_atoms',np.arange(len(ids))),('backbone',order)]:
        prefix = args.output/f'chain_{args.molecule}_{label}_centered'
        write_data(prefix.with_suffix('.data'),atoms[indices],coords[0,indices],bonds,bounds,masses)
        with prefix.with_suffix('.lammpstrj').open('w',encoding='ascii',newline='\n') as f:
            for step,xyz in zip(steps,coords):
                write_dump(f,step,bounds,atoms[indices],xyz[indices])
    np.savez_compressed(args.output/'backbone_frames.npz',
        coordinates_A=coords[:,order],steps=np.array(steps),times_ps=np.array(steps)*args.timestep_fs/1000,
        backbone_atom_ids=ids[order],original_boxes_A=np.stack(boxes),
        reconstruction_center_A=np.stack(centers))
    with (args.output/'verification.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    comparison = ROOT/'chain_structure_373K_150_165_2ps/per_chain_metrics.csv'
    reference_error = None
    if args.trajectory.resolve() == parser.get_default('trajectory').resolve():
        with comparison.open(encoding='utf-8-sig') as f:
            reference={int(r['step']):float(r['end_to_end_A']) for r in csv.DictReader(f)
                if r['stress_MPa']=='150' and r['molecule_id']==str(args.molecule)}
        if set(reference) != set(steps):
            raise ValueError('Frame coverage differs from the prior independent analysis')
        reference_error = max(abs(r['end_to_end_A']-reference[r['step']]) for r in metrics)
        if reference_error > 1e-7:
            raise ValueError('End-to-end distance disagrees with prior independent analysis')
    manifest = {'molecule_id':args.molecule,'atom_count':len(ids),'backbone_atom_count':len(order),
        'bond_count':len(bonds),'frame_count':len(steps),'first_time_ps':metrics[0]['time_ps'],
        'last_time_ps':metrics[-1]['time_ps'],'step_intervals':np.unique(np.diff(steps)).tolist(),
        'trajectory':str(args.trajectory.resolve()),'topology':str(args.topology.resolve()),
        'source_bytes':args.trajectory.stat().st_size,'source_mtime_ns':args.trajectory.stat().st_mtime_ns,
        'atom_ids_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),
        'translation':'Subtract backbone geometric centroid each frame; no rotation or rescaling',
        'periodic_reconstruction':'Bond type 1 ordered backbone; minimum-image bonds using each frame cell; side branches traversed from backbone',
        'output_boundary':'Nonperiodic visualization cell enclosing every frame; not an MD restart',
        'maximum_bond_A':max(r['max_bond_A'] for r in metrics),
        'maximum_backbone_bond_A':max(r['max_backbone_bond_A'] for r in metrics),
        'maximum_bond_reconstruction_error_A':max(r['bond_reconstruction_residual_A'] for r in metrics),
        'prior_end_to_end_max_error_A':reference_error}
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False),flush=True)
    print(f'Completed in {time.monotonic()-started:.1f} seconds',flush=True)


if __name__ == '__main__':
    main()
