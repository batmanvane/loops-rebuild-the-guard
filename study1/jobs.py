import itertools
for s in range(4):
    for d in ['pointer','heat','table']:
        for k in ['reread','carry']:
            for sg in ['0.0','1.5','0.5']: print('run.py',d,k,sg,s,'runs')
        print('run.py',d,'stack','0.0',s,'runs')
    print('cot.py',s,'runs')
