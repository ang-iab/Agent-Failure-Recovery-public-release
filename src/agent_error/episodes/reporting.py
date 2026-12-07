"""Generate report tables directly from the completed measured summaries."""
from pathlib import Path
import pandas as pd
from .common import OUT

LABELS={'L1':'L1 lexical history','E3':'GRU','Wh':'Wh unconditional','Wg':'Wg gated',
        'E3_nonrel':'GRU + counts','E3_rel':'GRU + relations','Wg_T1w0.1':'Wg + T1 ($\\lambda=.1$)'}

def run():
    root=Path('report/tables');root.mkdir(exist_ok=True)
    nested=pd.read_csv(OUT/'nested_summary.csv');nested=nested[nested.target==.1].set_index('model')
    dev=pd.read_csv(OUT/'development_summary.csv');dev=dev[dev.target==.1].set_index('model')
    lines=[]
    for model in LABELS:
        r=nested.loc[model]
        if model=='L1':ds='.5908';fs=f'{r.macro_f1_mean:.4f}'
        else:
            d=dev.loc[model];ds=f'{d.macro_f1_mean:.4f}'+('$^{\\dagger}$' if d.n_seeds==1 else '')
            fs=f'{r.macro_f1_mean:.4f} $\\pm$ {r.macro_f1_sd:.4f}'
        lines.append(f'{LABELS[model]} & {ds} & {fs} & {100*r.episode_detection_rate_mean:.1f}/{100*r.episode_miss_rate_mean:.1f} & {100*r.episode_onset_recall_mean:.1f} & {100*r.exit_false_alarm_rate_mean:.1f} & {100*r.clean_trajectory_far_mean:.1f} \\\\')
    table='''\\begin{table*}[t]
\\centering
\\caption{New train/dev results; original test locked. OOF metrics pool three folds separately per seed, then average seeds 467/468/469; F1 uncertainty here is sample SD. L1 uses its preserved single-seed OOF fits. Development uses three seeds for Wh/Wg/GRU (Wh/Wg at common LR .001); $^{\\dagger}$ denotes one-seed screening. Threshold columns use the nominal 10\\% calibration target, with strict episode detection/miss, onset flags, exit false flags, and realized clean-trajectory FAR (percent). Identical targets do not ensure equal realized FAR.}
\\label{tab:episode-main}
\\begin{tabular}{lrrrrrr}
\\toprule
Model & Dev F1 & Pooled OOF F1 & Episode hit/miss & Onset & Exit FA & Clean FAR \\\\
\\midrule
'''+ '\n'.join(lines)+'''
\\bottomrule
\\end{tabular}
\\end{table*}
'''
    (root/'episode_main_float.tex').write_text(table)
    screen=pd.read_csv(OUT/'development_results.csv');screen=screen[(screen.seed==467)&(screen.target==.1)].set_index('model')
    rows=[]
    for suffix,label in [('', 'Unchanged base'),('_nonrel','Count branch'),('_rel','Relation branch'),('_T1w0.1','T1, $\\lambda=.1$'),('_T1w0.3','T1, $\\lambda=.3$'),('_T2w1','T2, $\\beta=1$'),('_T2w2','T2, $\\beta=2$')]:
        rows.append(f'{label} & {screen.loc["E3"+suffix,"macro_f1"]:.4f} & {screen.loc["Wg"+suffix,"macro_f1"]:.4f} \\\\')
    (root/'episode_screen.tex').write_text('''\\begin{table}[t]
\\centering
\\caption{Development macro-F1, seed 467. Fixed LR: GRU .0003, Wg .001. Epochs use development selection; no outer labels select these extensions.}
\\label{tab:screen}
\\begin{tabular}{lrr}\\toprule
Training/features & GRU & Wg \\\\\\midrule
'''+ '\n'.join(rows)+'''
\\bottomrule\\end{tabular}
\\end{table}
''')
    rows=[]
    for model in ['E3','Wh','Wg','Wg_T1w0.1']:
        r=nested.loc[model];rows.append(f'{LABELS[model]} & {100*r.argmax_onset_mean:.1f} & {100*r.argmax_continuing_mean:.1f} & {100*r.argmax_exit_mean:.1f} \\\\')
    (root/'episode_transitions.tex').write_text('''\\begin{table}[t]
\\centering
\\caption{Argmax incorrect predictions (\\%), pooled OOF then averaged over three seeds. Onset/continuing columns are recall; exit is a false-incorrect rate. These are classification outputs, distinct from thresholded alarms in Table~\\ref{tab:episode-main}.}
\\label{tab:transitions}
\\begin{tabular}{lrrr}\\toprule
Model & Onset & Continuing & Exit \\\\\\midrule
'''+ '\n'.join(rows)+'''
\\bottomrule\\end{tabular}
\\end{table}
''')
    print('Three report tables generated from saved measured results.')

if __name__=='__main__':run()
