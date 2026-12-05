"""List which data files each notebook reads and writes, and flag reads of files made by a later notebook."""
import json, re
from pathlib import Path

READ = re.compile(r'(?:read_csv|load_curves|load_by_workout|np\.load|open)\(\s*[^)]*?["\']([\w.\-]+\.(?:csv|json|npz))["\']')
WRITE = re.compile(r'to_csv\(\s*[^)]*?["\']([\w.\-]+\.(?:csv|json|npz|png))["\']|savefig\([^)]*?["\']([\w.\-]+\.png)["\']'
                   r'|save_curves\(\s*\w+|["\']([\w.\-]+\.(?:csv|json|npz))["\']\s*$')
NAME = re.compile(r'["\']([\w.\-]+\.(?:csv|json|npz|png))["\']')

made_by = {}
for nb in sorted(Path("notebooks").glob("[0-9][0-9]_*.ipynb")):
    cells = json.loads(nb.read_text())["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    names = set(NAME.findall(code))
    writes = {n for n in names if re.search(rf'(to_csv|savefig|save_curves|savez)\([^\n]*{re.escape(n)}|{re.escape(n)}[^\n]*\.(to_csv|savefig)', code)
              or re.search(rf'open\([^\n]*{re.escape(n)}[^\n]*["\']w', code)}
    reads = names - writes
    print(f"\n{nb.name}\n  reads : {sorted(reads)}\n  writes: {sorted(writes)}")
    for r in reads:
        if r not in made_by and r != "endomondoHR_proper.json":
            print(f"  !! {r} is not written by any earlier notebook")
    for w in writes:
        made_by.setdefault(w, nb.name)
