"""Check the Python computation against the original submission scripts."""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
manifest = json.loads((repo / 'inputs.json').read_text())


def computation(source):
    """Ignore only installation calls, directory setup, print adapter and graph check."""
    body = ast.parse(source).body
    first = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == "LANDUSE_DIR")
    for node in body[first:]:
        if isinstance(node, ast.If) and ast.unparse(node.test) == 'CHECK_GRAPH':
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if ast.unparse(call.func) == '_install_packages':
                continue
            if ast.unparse(call.func) == 'display':
                call.func = ast.Name(id='print', ctx=ast.Load())
        yield ast.dump(node)


for i, name in enumerate(('单年预测', '双年预测', '三年预测'), 1):
    raw = (Path(sys.argv[1]) / (name + '.py')).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest[str(i)]['source_sha256']
    original = raw.decode().replace('os.path.join(MOUNT_DIR, "MyDrive", "NEW_SUZHOU_2to1")', 'DATA_DIR')
    original = original.replace('run your drive mount block first.', 'use run.py.')
    original = re.sub(r'"/content/drive/MyDrive/1025GHSL_Suzhou/([^"]+)"',
                      r'os.path.join(DATA_DIR, "\1")', original)
    local = (repo / 'workflows' / f'window_{i}.py').read_text()
    expected, actual = list(computation(original)), list(computation(local))
    assert expected == actual, f'Window {i} differs'
    print(f'Window {i}: {len(actual)} matching top-level statements')
