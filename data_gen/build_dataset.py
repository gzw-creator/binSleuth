#!/usr/bin/env python3
"""Build ELF NoCtx/NormalCtx samples with isolated IDALib subprocesses."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

from dataset_format import INSTRUCTION, OUTPUT_PREFIX, CONTEXT_HEADER, mask

RUNTIME = {'_start','_init','_fini','frame_dummy','register_tm_clones',
           'deregister_tm_clones','__do_global_dtors_aux','__libc_csu_init',
           '__libc_csu_fini','_dl_relocate_static_pie'}


def elf_base(path, arch=None):
    """ELF link-time base, including PIE and 32/64-bit, little/big endian."""
    with path.open('rb') as stream:
        header = stream.read(64)
        if len(header) < 52 or header[:4] != b'\x7fELF' or header[4] not in (1, 2) or header[5] not in (1, 2):
            raise ValueError('Expected ELF32/ELF64')
        bits = header[4]
        endian = '<' if header[5] == 1 else '>'
        kind, machine = struct.unpack_from(endian + 'HH', header, 16)
        expected = {'arm_32': (1,40), 'mips_32': (1,8), 'x86_32': (1,3), 'x86_64': (2,62)}
        if kind not in (2,3) or (arch and (bits,machine) != expected[arch]):
            raise ValueError('ELF type or architecture mismatch')
        phoff = struct.unpack_from(endian + ('Q' if bits == 2 else 'I'), header, 32 if bits == 2 else 28)[0]
        size, count = struct.unpack_from(endian + 'HH', header, 54 if bits == 2 else 42)
        bases = []
        for i in range(count):
            stream.seek(phoff + i * size)
            entry = stream.read(size)
            if len(entry) < (56 if bits == 2 else 32):
                raise ValueError('Truncated ELF program header')
            if struct.unpack_from(endian + 'I', entry)[0] == 1:
                offset, address = struct.unpack_from(endian + ('QQ' if bits == 2 else 'II'), entry, 8 if bits == 2 else 4)
                bases.append(address-offset)
        if not bases:
            raise ValueError('ELF has no loadable segment')
        return min(bases)


def save(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def function_symbols(binary):
    """Accept only defined ELF STT_FUNC symbols, never section or data labels."""
    result=subprocess.run(['readelf','--wide','--symbols',str(binary)],
                          check=True,capture_output=True,text=True,
                          env=dict(os.environ,LC_ALL='C'))
    symbols=defaultdict(set)
    for line in result.stdout.splitlines():
        parts=line.split(None,7)
        if len(parts)!=8 or not parts[0].endswith(':') or parts[3]!='FUNC' or not parts[6].isdigit():
            continue
        name=parts[7].split()[0].split('@',1)[0]
        if name and not name.startswith('.'):
            symbols[name].add(int(parts[1],16))
    return symbols


def worker(task):
    """One process per binary: IDA state is never shared across worker threads."""
    binary=Path(task['binary']); part=Path(task['part']); part.mkdir(parents=True,exist_ok=True)
    symbols=function_symbols(binary)
    aliases=defaultdict(list)
    for name,addresses in symbols.items():
        if name in RUNTIME or name.startswith(('_GLOBAL__sub_I_', '__x86.get_pc_thunk')):
            continue
        for address in addresses:
            aliases[address].append(name)
    selected=sorted(aliases)
    if task['max_functions']:
        selected=selected[:task['max_functions']]
    reused = {}
    if task.get('noctx_part'):
        source = Path(task['noctx_part'])
        previous = json.loads((source/'report.json').read_text())
        old = previous['task']
        if previous.get('status') != 'complete' or old['contexts'] != 0:
            raise ValueError('Expected a completed NoCtx build')
        for key in ('binary', 'source_size', 'source_mtime_ns', 'arch', 'opt'):
            if old[key] != task[key]:
                raise ValueError(f'NoCtx source mismatch: {key}')
        with (source/'data.jsonl').open() as data, (source/'source_index.jsonl').open() as index:
            for line, provenance in zip(data, index, strict=True):
                row = json.loads(line)
                address = int(json.loads(provenance)['symbol_address'], 16)
                reused[address] = row
        if not reused or not set(reused).issubset(aliases):
            raise ValueError('NoCtx targets are empty or absent from binary symbols')
        selected = sorted(reused)
    report=dict(task=task,status='running',symbol_addresses=len(aliases),selected=len(selected),
                rows=0,skipped=[],function_name_source='unstripped ELF symbols')
    if not selected:
        # Missing symbols must not silently produce guessed ground-truth names.
        raise ValueError(f'No usable function symbols in {binary}; provide its unstripped counterpart')
    import idapro
    import ida_funcs
    import ida_hexrays
    import ida_lines
    import ida_name
    import ida_nalt
    import idautils

    with tempfile.TemporaryDirectory(prefix='binsleuth-native-') as scratch:
        stripped=Path(scratch)/binary.name
        shutil.copyfile(binary,stripped)
        subprocess.run([task['strip_tool'],'--strip-all',str(stripped)],check=True)
        opened=False
        try:
            result=idapro.open_database(str(stripped),run_auto_analysis=True)
            if result!=0:
                raise RuntimeError(f'IDA database open failed: {result}')
            opened=True
            if not ida_hexrays.init_hexrays_plugin():
                raise RuntimeError('The licensed x86_64 Hex-Rays decompiler is unavailable')
            bias=int(ida_nalt.get_imagebase())-elf_base(binary,task['arch'])
            report['address_bias']=bias
            cache={}
            failures=set()

            def decompile(ea):
                if ea in cache:
                    return cache[ea]
                if ea in failures:
                    return None
                func=ida_funcs.get_func(ea)
                if (not func or int(func.start_ea)!=ea or
                    func.flags & (ida_funcs.FUNC_LIB|ida_funcs.FUNC_THUNK)):
                    failures.add(ea);return None
                try:
                    cfunc=ida_hexrays.decompile(ea)
                    if not cfunc:
                        failures.add(ea);return None
                    code='\n'.join(ida_lines.tag_remove(line.line).rstrip() for line in cfunc.get_pseudocode())
                    if re.search(r'positive sp value has been detected|local variable allocation has failed',code,re.IGNORECASE):
                        failures.add(ea);return None
                    cache[ea]=code
                    return code
                except Exception:
                    failures.add(ea);return None

            output=part/'data.jsonl.tmp'; index=part/'source_index.jsonl.tmp'
            with output.open('w') as out,index.open('w') as provenance:
                for number,address in enumerate(selected,1):
                    ea=address+bias
                    code=reused[address]['input'] if address in reused else decompile(ea)
                    if not code:
                        report['skipped'].append(dict(address=hex(address),reason='not_exact_function_start_or_decompile_failed_or_library_thunk'))
                        continue
                    stripped_name=ida_name.get_name(ea)
                    masked = code if address in reused else mask(code, stripped_name)
                    if '[MASK]' not in masked.split('{', 1)[0]:
                        report['skipped'].append(dict(address=hex(address),reason='target_declaration_not_maskable'))
                        continue
                    contexts=[];seen={ea}
                    if task['contexts']:
                        callers=set()
                        for ref in idautils.CodeRefsTo(ea,False):
                            func=ida_funcs.get_func(ref)
                            if func:
                                callers.add(int(func.start_ea))
                        callees=set()
                        for item in idautils.FuncItems(ea):
                            for ref in idautils.CodeRefsFrom(item,False):
                                func=ida_funcs.get_func(ref)
                                if func and int(func.start_ea)==ref:
                                    callees.add(ref)
                        for relation,candidates in (('caller',callers),('callee',callees)):
                            kept=0
                            for context_ea in sorted(candidates-seen):
                                context=decompile(context_ea)
                                if context:
                                    seen.add(context_ea);kept+=1
                                    contexts.append((relation,context_ea,context))
                                if kept>=task['contexts']:
                                    break
                    if contexts:
                        masked+='\n\n'+CONTEXT_HEADER+'\n'+'\n\n'.join(c[2] for c in contexts)
                    names=sorted(set(aliases[address]),key=lambda name:(name.startswith('__'),len(name),name))
                    row=dict(instruction=INSTRUCTION,input=masked,output=reused[address]['output'] if address in reused else OUTPUT_PREFIX+names[0],
                             proj=task['project'],arch=task['arch'],opt=task['opt'])
                    out.write(json.dumps(row,ensure_ascii=False)+'\n')
                    report['rows']+=1
                    provenance.write(json.dumps(dict(row=report['rows'],binary=str(binary),
                        symbol_address=hex(address),ida_address=hex(ea),aliases=names,
                        contexts=[dict(relation=r,address=hex(a)) for r,a,c in contexts]))+'\n')
                    if number%100==0:
                        print(f'{number}/{len(selected)} functions, {report["rows"]} records',flush=True)
            if not report['rows']:
                raise RuntimeError('No usable function records; inspect symbol alignment and decompiler availability')
            output.replace(part/'data.jsonl');index.replace(part/'source_index.jsonl')
            report['status']='complete'
            save(part/'report.json',report)
        finally:
            if opened:
                idapro.close_database(save=False)


def launch(task,python):
    part=Path(task['part']);part.mkdir(parents=True,exist_ok=True)
    report=part/'report.json'
    if report.exists():
        previous=json.loads(report.read_text())
        if (previous.get('status')=='complete' and previous.get('task')==task and
            (part/'data.jsonl').exists() and (part/'source_index.jsonl').exists()):
            return previous['rows'],'resumed'
    config=part/'task.json';save(config,task)
    with (part/'ida.log').open('w') as log:
        result=subprocess.run([python,str(Path(__file__).resolve()),'--worker-task',str(config)],
                              stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'IDA worker failed for {task["binary"]}; inspect {part/"ida.log"}')
    return json.loads(report.read_text())['rows'],'built'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', choices=['arm_32','mips_32','x86_32','x86_64'], default='x86_64')
    parser.add_argument('--bin-root',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--ida-python',default=sys.executable,help='Python with working IDALib and Hex-Rays licenses')
    parser.add_argument('--workers',type=int,default=1,help='Concurrent IDA processes; constrained by available licenses')
    parser.add_argument('--opt',choices=['O0','O1','O2','O3'],action='append')
    parser.add_argument('--project')
    parser.add_argument('--binary',help='Exact binary filename for a smoke run')
    parser.add_argument('--limit-binaries',type=int,default=0)
    parser.add_argument('--max-functions',type=int,default=0,help='Per-binary function limit; zero processes all symbols')
    parser.add_argument('--noctx-dir', type=Path, help='Completed NoCtx build directory; reuse its targets and pseudocode')
    parser.add_argument('--contexts',type=int,default=0,help='Maximum successful caller and callee contexts each; zero gives NoCtx')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--strip-tool',default='strip')
    parser.add_argument('--worker-task',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker_task:
        worker(json.loads(args.worker_task.read_text()));return
    if args.bin_root is None or args.output is None:
        parser.error('--bin-root and --output are required')
    if args.workers<1 or min(args.limit_binaries,args.max_functions,args.contexts)<0:
        parser.error('Workers must be positive and limits must be nonnegative')
    if args.noctx_dir and args.contexts == 0:
        parser.error('--noctx-dir requires --contexts greater than zero')
    if args.noctx_dir and args.noctx_dir.resolve() == args.output.resolve():
        parser.error('NoCtx source and NormalCtx output directories must differ')
    strip=shutil.which(args.strip_tool)
    if not strip or not shutil.which('readelf'):
        parser.error('Both strip and readelf must be installed')
    args.output=args.output.resolve();tasks=[]
    for opt in sorted(args.opt or ['O0','O1','O2','O3']):
        root=args.bin_root/opt
        if not root.is_dir():
            raise FileNotFoundError(root)
        for project in sorted(p for p in root.iterdir() if p.is_dir()):
            if args.project and project.name!=args.project:
                continue
            for binary in sorted(project.rglob('*')):
                if binary.is_symlink() or not binary.is_file() or (args.binary and binary.name!=args.binary):
                    continue
                try:
                    elf_base(binary,args.arch)
                except ValueError:
                    continue
                stat=binary.stat()
                key=binary.relative_to(project).as_posix().encode().hex()
                tasks.append(dict(arch=args.arch,binary=str(binary.resolve()),project=project.name,opt=opt,
                    source_size=stat.st_size,source_mtime_ns=stat.st_mtime_ns,
                    part=str(args.output/'parts'/opt/project.name/key),strip_tool=strip,
                    noctx_part=str(args.noctx_dir.resolve()/'parts'/opt/project.name/key) if args.noctx_dir else None,
                    contexts=args.contexts,max_functions=args.max_functions,schema_version=3))
    if args.limit_binaries:
        tasks=tasks[:args.limit_binaries]
    if not tasks:
        parser.error('No matching executable/shared ELF files')
    args.output.mkdir(parents=True,exist_ok=True)
    plan=dict(status='planned',binary_count=len(tasks),projects=sorted({t['project'] for t in tasks}),
              contexts_per_relation=args.contexts,optimization_source='binary parent directory',tasks=tasks)
    save(args.output/'build_plan.json',plan)
    print(f'{len(tasks)} binaries, {len(plan["projects"])} projects',flush=True)
    if args.dry_run:
        return
    failed=[];rows=0
    save(args.output/'build_status.json',dict(status='running',completed_binaries=0,
        total_binaries=len(tasks),successful_rows=0,failed=[]))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(launch,task,args.ida_python):task for task in tasks}
        for done,future in enumerate(as_completed(futures),1):
            task=futures[future]
            try:
                count,state=future.result();rows+=count
                print(f'[{done}/{len(tasks)}] {state}: {task["opt"]}/{task["project"]}/{Path(task["binary"]).name}: {count} rows',flush=True)
            except Exception as exc:
                failed.append(dict(binary=task['binary'],error=str(exc)));print(str(exc),file=sys.stderr,flush=True)
            save(args.output/'build_status.json',dict(status='running',completed_binaries=done,
                total_binaries=len(tasks),successful_rows=rows,failed=failed))
    if failed:
        save(args.output/'build_status.json',dict(status='failed',failed=failed,successful_rows=rows))
        raise RuntimeError('Some binaries failed; successful parts are retained for a resumable rerun')
    total=0
    for opt in sorted({t['opt'] for t in tasks}):
        destination=args.output/f'{args.arch}_{opt}_test.jsonl'
        with destination.with_suffix('.jsonl.tmp').open('w') as out:
            for task in tasks:
                if task['opt']==opt:
                    with (Path(task['part'])/'data.jsonl').open() as source:
                        for line in source:
                            row=json.loads(line)
                            assert set(row)=={'instruction','input','output','proj','arch','opt'}
                            assert row['arch']==args.arch and row['opt']==opt
                            out.write(line);total+=1
        destination.with_suffix('.jsonl.tmp').replace(destination)
    assert total==rows
    save(args.output/'build_status.json',dict(status='complete',rows=rows,binaries=len(tasks),
        project_count=len(plan['projects']),sampling_applied=False,
        note='Raw native extraction; no cross-project clone filtering or five-fold sampling has been applied.'))
    print(f'Completed native extraction: {rows} rows',flush=True)


if __name__=='__main__':
    main()
