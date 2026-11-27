"""Tác giả: Nhóm 17 TriCore; Kiểm thử hồi quy giao diện CLI hỗ trợ bởi AI (chỉ dùng thư viện chuẩn stdlib)."""
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    binary = Path(sys.argv[1]).resolve()
    root = next(p for p in Path(__file__).resolve().parents if (p / 'src/main.cu').is_file())
    with tempfile.TemporaryDirectory(prefix='tricore_cli_') as temp:
        output = Path(temp)/'panorama.png'
        base = [str(binary), 'data/benchmark/bedroom_left_1280.jpg',
                'data/benchmark/bedroom_right_1280.jpg', str(output)]
        for option, values, message in [
            ('--version', ['abc', '', '0abc', '-1', '1.5', '999999999999999999999'],
             'version must be a nonnegative integer'),
            ('--runs', ['abc', '', '2abc', '0', '-5', '1.5', '999999999999999999999'],
             'runs must be a positive integer')]:
            for value in values:
                args = base + (['--version', '0'] if option=='--runs' else []) + [option, value]
                result = subprocess.run(args,cwd=root,capture_output=True,text=True,timeout=30)
                assert result.returncode!=0 and message in result.stderr, (args,result.stdout,result.stderr)
                assert not output.exists(), 'Invalid CLI must not create an image'
        for flags in [['--version'], ['--version','0','--runs'], ['--version','99']]:
            result=subprocess.run(base+flags,cwd=root,capture_output=True,text=True,timeout=30)
            assert result.returncode!=0 and not output.exists()
        result=subprocess.run(base+['--version','0','--runs','1'],cwd=root,
                              capture_output=True,text=True,timeout=180)
        assert result.returncode==0 and output.is_file(), (result.stdout,result.stderr)
        assert sum(line.startswith('CSV,') for line in result.stdout.splitlines())==1
    print('PASS CLI: malformed/overflow/missing integers rejected, planned version rejected, V0 --runs 1 accepted')


if __name__=='__main__':
    main()
