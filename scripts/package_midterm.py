"""Đóng gói tệp ZIP nộp bài giữa kỳ: Group17_Midterm.ipynb + src/ (theo đúng đề bài),
kèm theo các thư mục notebook cần để chạy (include/, scripts/, tests/, data/). Các kết quả
sinh tự động KHÔNG được đóng gói vì notebook sẽ tự tái sinh khi chạy."""
from pathlib import Path
import sys
import zipfile

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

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
                    'data/synthetic/*','data/raw/*']:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file(): entries.append((path,path.relative_to(ROOT).as_posix()))
    for name in ['README.md','Makefile','requirements.txt','data/README.md','results/README.md',
                 'docs/README.md','scripts/README.md','tests/README.md',
                 'docs/guides/testing-stage45.md','docs/guides/prepare_data.md','docs/guides/projections.md']:
        path=ROOT/name
        if path.is_file(): entries.append((path,name))
    names=[name for _,name in entries]
    if len(names)!=len(set(names)): raise RuntimeError('Duplicate archive entries')
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for source,name in entries: archive.write(source,name)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None: raise RuntimeError('ZIP integrity failure')
        assert 'src/main.cu' in archive.namelist()
        assert len([n for n in archive.namelist()
                    if Path(n).parent == Path('data/benchmark') and n.endswith('.jpg')]) == 24
        assert not any('/backup/' in n or n.endswith('.exe') or n.startswith('.git/') for n in archive.namelist())
    rel_out = output.relative_to(ROOT).as_posix()
    print(f'{rel_out}: {len(entries)} files, {output.stat().st_size/1024/1024:.1f} MiB; integrity PASS')
    return output


if __name__=='__main__': package()
