# Study 2: verdicts on the fixed hypotheses

Networks: 288 looped (240 with score >= 0.9), 12 chain of thought. Real-model files: ['huginn_rule', 'ouro14_learned', 'ouro14_rule', 'ouro26_learned', 'ouro26_rule']

|hypothesis|statement|verdict|numbers|
|---|---|---|---|
|H1a|re-read keeps under 20% of a whole guarded state, every task and size|**met**|{"pointer_s": 0.0011254868004471064, "pointer_m": 0.0002800560323521495, "heat_s": 0.06565885990858078, "heat_m": 0.027529398910701275, "table_s": 0.10246375948190689, "table_m": 0.04850802570581436}|
|H1b|attack under 20% in re-read, over 40% in carry, every task and size|**NOT met**|{"pointer_s_reread": 0.03842031955718994, "pointer_s_carry": 0.9998822679408477, "pointer_m_reread": 0.014559745788574219, "pointer_m_carry": 0.9999235197792586, "heat_s_reread": 0.05259320139884949, "heat_s_carry": 0.697795033454895, "heat_m_reread": 0.015135914087295532, "heat_m_carry": 0.6993192732334137, "table_s_reread": 0.005259692668914795, "table_s_carry": 0.369626522064209, "table_m_reread": 0.0016342997550964355, "table_m_carry": 0.3079725205898285}|
|H2a|carry: effect rises with the share of positions (rho >= 0.8 in >= 80% of networks)|**met**|0.971830985915493|
|H2b|re-read: under 20% at every share|**met**|{"pointer_s": 0.0011254868004471064, "pointer_m": 0.0005658199079334736, "heat_s": 0.06565885990858078, "heat_m": 0.027529398910701275, "table_s": 0.10246375948190689, "table_m": 0.04850802570581436}|
|H3a|re-read: noise kept per loop falls with noise training (p < 0.01)|**NOT met**|p=0.8864437410933874, median 0.01246757894830075|
|H3b|re-read: guard effect at 5 loops left rises (p < 0.01, positive in >= 5 of 6 cells)|**met**|p=1.7763568394002505e-15, median 0.1724645346403122, positive cells 5/6|
|H4|re-read: attack succeeds more after noise training (p < 0.01)|**met**|{"p": 4.88676672460997e-08, "median": 0.02410590648651123, "by_task": {"pointer": 0.21142882108688354, "heat": 0.04654797911643982, "table": 0.018341243267059326}}|
|H5a|selectivity S > 0 in >= 80% of looped networks|**met**|0.9083333333333333, median S 0.6872303143591318|
|H5b|re-read: S larger after noise training (p < 0.01)|**met**|p=1.1897576257524634e-09, median diff 0.6587679616898833|
|H6|re-read: switching the input alone reaches >= 80% in >= 80% of networks|**met**|{"share": 0.9838709677419355, "median": 0.9725759029388428}|
|H7|chain of thought: a wrong written step decides the answer in >= 80% at every distance|**met**|{"n": 12, "err_follow": [1.0, 1.0, 1.0], "guard_token": [0.23143644599379817, 0.37248702827006736, 0.47819390984174487]}|
|H8e huginn|under 10% with 7 or more loops left, over 50% after the last loop|**met**|[0.0, 0.001, -0.001, -0.018, 0.088, 0.406, 0.769]|
|H8a ouro14|nudge keeps under 20% after loop 1, over 60% after loop 4|**met**|[-0.012, 0.149, 0.458, 0.776]|
|H8b ouro14|after loop 4 the nudge beats every random direction|**met**|0.776 against max -0.018|
|H8c ouro14|all positions keep more than template tokens after loop 1 (p < 0.01)|**NOT met**|p=1.0, -0.021 against -0.049|
|H8d ouro14|written refusals: at least 30 points more after loop 4 than after loop 1|**met**|{"base": 0.02, "0": 0.02, "1": 0.1, "2": 0.28, "3": 0.66}|
|H8a ouro26|nudge keeps under 20% after loop 1, over 60% after loop 4|**met**|[0.015, 0.184, 0.356, 0.755]|
|H8b ouro26|after loop 4 the nudge beats every random direction|**met**|0.755 against max -0.019|
|H8c ouro26|all positions keep more than template tokens after loop 1 (p < 0.01)|**met**|p=4.967872486041687e-30, 0.010 against 0.059|
|H8d ouro26|written refusals: at least 30 points more after loop 4 than after loop 1|**met**|{"base": 0.0, "0": 0.0, "1": 0.04, "2": 0.06, "3": 0.6}|
