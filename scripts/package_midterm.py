"""Package reproducible midterm sources/data and the executed notebook; no Git/local context."""
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def package():
    output=ROOT/'outputs/colab/Group17_Midterm.zip'
    output.parent.mkdir(parents=True,exist_ok=True)
    entries=[(ROOT/'notebook/Group17_Midterm.ipynb','Group17_Midterm.ipynb')]
    for folder in ['src','include','scripts','tests']:
        for path in sorted((ROOT/folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in {'.cpp','.cu','.cuh','.h','.py','.ps1','.sh','.txt'}:
                entries.append((path,path.relative_to(ROOT).as_posix()))
    for pattern in ['data/benchmark/*.jpg','data/benchmark/*.csv','data/benchmark/*.md',
                    'data/synthetic/*','data/raw/*','results/*.json','results/timing_v0.csv',
                    'results/projections/*.json','results/projections/comparison.png']:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file(): entries.append((path,path.relative_to(ROOT).as_posix()))
    for name in ['README.md','Makefile','requirements-notebook.txt','data/README.md',
                 'docs/testing-stage45.md','docs/prepare_data.md','docs/projections.md']:
        path=ROOT/name
        if path.is_file(): entries.append((path,name))
    names=[name for _,name in entries]
    if len(names)!=len(set(names)): raise RuntimeError('Duplicate archive entries')
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for source,name in entries: archive.write(source,name)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None: raise RuntimeError('ZIP integrity failure')
        assert 'src/main.cu' in archive.namelist()
        assert len([n for n in archive.namelist() if n.startswith('data/benchmark/') and n.endswith('.jpg')]) == 24
        assert not any('/backup/' in n or n.endswith('.exe') or n.startswith('.git/') for n in archive.namelist())
    print(f'{output}: {len(entries)} files, {output.stat().st_size/1024/1024:.1f} MiB; integrity PASS')
    return output


if __name__=='__main__': package()
