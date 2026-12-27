"""Like pick.py, but only for the given line numbers: pick_some.py 35 36 38. The other picks stay as they are."""
import sys, json
src = open('pick.py').read(); only = {int(x) for x in sys.argv[1:]}; old = json.load(open('picked.json'))
src = src.replace("for i, l in enumerate(L):\n", f"for i, l in enumerate(L):\n    if i not in {only}: out.append(dict(OLD[i])); assert OLD[i]['text'] == l['text'], i; continue\n", 1); assert 'OLD[i]' in src
exec(compile(src, 'pick_some', 'exec'), dict(OLD=old, __name__='__main__'))
