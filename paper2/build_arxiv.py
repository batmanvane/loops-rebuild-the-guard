"""Makes arxiv/ from paper.tex (written by build.py): same text, set with pdfLaTeX and fonts that TeX Live ships, for the transfer HAL -> arXiv."""
import re, shutil, subprocess
t = open('paper.tex').read()
def rep(a, b):
    global t; assert t.count(a) == 1, (t.count(a), a); t = t.replace(a, b)
rep(r'\documentclass[10pt,a4paper,twocolumn]{article}', '\\pdfoutput=1\n% latex-command: pdflatex\n\\documentclass[10pt,a4paper,twocolumn]{article}')
t = re.sub(r'(?m)^% Layout 3.*\n', '', t)
rep(r'\usepackage{fontspec,unicode-math,graphicx,', r'''\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}
\IfFileExists{stix2.sty}{\usepackage{stix2}}{\usepackage{newtxtext,newtxmath}}\renewcommand{\ttdefault}{lmtt}
\usepackage[scaled=.92]{helvet}\usepackage{newunicodechar}\newunicodechar{−}{\ensuremath{-}}
\IfFileExists{xurl.sty}{\usepackage{xurl}}{\usepackage[hyphens]{url}}
\usepackage{graphicx,''')
rep('microtype,xurl,dblfloatfix', 'microtype,dblfloatfix')
t = re.sub(r'(?m)^\\setmainfont.*\n\\setsansfont.*\n', '', t); assert 'setmainfont' not in t and 'setsansfont' not in t
open('arxiv/paper.tex', 'w').write(t)
for i in (1, 2, 3): shutil.copy(f'fig{i}.pdf', 'arxiv/')
for _ in range(3): r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'paper.tex'], cwd='arxiv', capture_output=True, text=True, errors='replace')
print('ok' if r.returncode == 0 else r.stdout[-2500:])
