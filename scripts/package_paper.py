"""Package the flat supplied paper sources only; never touch models or data."""
from pathlib import Path
import hashlib,json,zipfile
root=Path(__file__).resolve().parents[1]
files=['main.tex','main.bib','icml2021.sty','icml2021.bst','README.txt']
assert all((root/'paper'/p).is_file() for p in files)
source=(root/'paper/main.tex').read_text()
assert r'\icmlauthor{Ang Qi}' in source
assert r'\input{' not in source and r'\include{' not in source
output=root/'paper/CSCI467_Final_Overleaf.zip'
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
    for name in files:
        info=zipfile.ZipInfo(name,date_time=(2026,12,7,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        info.external_attr=0o644<<16;z.writestr(info,(root/'paper'/name).read_bytes())
with zipfile.ZipFile(output) as z:
    assert sorted(z.namelist())==sorted(files)
    assert all(z.read(name)==(root/'paper'/name).read_bytes() for name in files)
print(output)
