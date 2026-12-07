"""Static reproduction-map checks and saved-number comparisons; no model/data imports.

This checks documentation, parser literals, included aggregate hashes and paths.
It never executes the experimental commands or imports agent_error.
"""
from pathlib import Path
import ast
import csv
import hashlib
import json
import re
import shlex
import textwrap

ROOT = Path(__file__).resolve().parents[1]
checks = []


def require(condition, message):
    if not condition:
        raise AssertionError(message)
    checks.append(message)


def read_json(relative):
    return json.loads((ROOT / relative).read_text())


def csv_rows(relative):
    with (ROOT / relative).open() as stream:
        return list(csv.DictReader(stream))


def parser_literals(tree):
    flags, positional_choices, subcommands = set(), [], set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        if node.func.attr == 'add_argument':
            flags.update(n for n in names if n.startswith('-'))
            if names and not names[0].startswith('-'):
                for kw in node.keywords:
                    if kw.arg == 'choices':
                        try:
                            positional_choices.append(set(ast.literal_eval(kw.value)))
                        except (ValueError, TypeError):
                            pass
        elif node.func.attr == 'add_parser':
            subcommands.update(names)
    # The release CLI declares three subcommands in a literal tuple loop.
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_parser'
                     and n.args and isinstance(n.args[0], ast.Name)
                     and n.args[0].id == node.target.id]
            if calls:
                try:
                    subcommands.update(ast.literal_eval(node.iter))
                except (ValueError, TypeError):
                    pass
    return flags, positional_choices, subcommands


def main():
    plan = read_json('docs/reproduction_map.json')
    guide = (ROOT / plan['documentation']).read_text()
    normalized = re.sub(r'\s+', ' ', guide.replace('\\\n', ' '))
    require([g['id'] for g in plan['groups']] == list(range(1, 9)), 'eight reported-result groups')
    require(plan['original_test_locked'] and not plan['experiment_commands_executed_in_revision'], 'test lock and no regeneration claim')
    require(not plan['full_fresh_environment_retraining_verified'], 'fresh full-retraining limitation retained')
    require('REPORTED_RESULTS.md' in (ROOT / 'docs/REPRODUCING.md').read_text(), 'main guide links complete map')
    require('REPORTED_RESULTS.md' in (ROOT / 'README.md').read_text(), 'README links complete map')
    commands = set()
    for group in plan['groups']:
        require(bool(group['paper'] and group['prerequisites'] and group['outputs'] and group['execution_status']), f"group {group['id']} protocol/output/status fields")
        for relative in group['configs']:
            require((ROOT / relative).is_file(), f'configuration exists: {relative}')
            read_json(relative)
        require(set(group['saved']) == set(group['saved_sha256']), f"group {group['id']} saved-file hash coverage")
        for relative in group['saved']:
            path = ROOT / relative
            require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == group['saved_sha256'][relative], f'saved aggregate unchanged: {relative}')
        for command in group['commands']:
            require(command in normalized, f'documented exact command: {command}')
            commands.add(command)
    parser_commands = 0
    for command in sorted(commands):
        args = shlex.split(command)
        require(args[0] == '.venv/bin/python', 'documented Python environment: ' + command)
        if args[1] == '-m':
            module = args[2]
            require(module.startswith('agent_error.'), 'project entry point: ' + module)
            path = ROOT / 'src' / (module.replace('.', '/') + '.py')
            require(path.is_file(), 'module exists: ' + module)
            tree = ast.parse(path.read_text(), filename=str(path))
            flags, choices, subcommands = parser_literals(tree)
            tail = args[3:]
            for token in tail:
                if token.startswith('--'):
                    require(token in flags, f'parser flag {module}: {token}')
            if tail and not tail[0].startswith('-') and (choices or subcommands):
                allowed = set().union(*choices, subcommands)
                require(tail[0] in allowed, f'parser command {module}: {tail[0]}')
            if '--device' in tail:
                require(tail[tail.index('--device') + 1] == 'cpu', 'CPU canonical command: ' + command)
            require(not (module == 'agent_error.experiment' and tail[0] != 'train'), 'legacy baseline restricted to train')
            parser_commands += 1
        else:
            path = ROOT / args[1]
            require(path.is_file(), 'script exists: ' + args[1])
            ast.parse(path.read_text(), filename=str(path))
    # Syntax-check embedded compatibility/setup snippets; never execute them.
    snippets = [textwrap.dedent(body) for _, body in re.findall(r"(?m)^([ ]*)\.venv/bin/python - <<'PY'\n(.*?)\n\1PY", guide, re.S)]
    for number, snippet in enumerate(snippets):
        ast.parse(snippet, filename=f'documentation-snippet-{number + 1}')
    require(len(snippets) == 3, 'three setup/metadata snippets parse without execution')
    for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', guide):
        if target.startswith(('http:', 'https:', '#')):
            continue
        relative = target.split('#')[0]
        require((ROOT / 'docs' / relative).is_file(), 'local documentation link: ' + relative)
    # Formatting existing measurements is permitted; no metrics are recalculated.
    paper = (ROOT / 'paper/main.tex').read_text()
    rows = csv_rows('reference_results/midterm/main_results.csv')
    for family in ('M0', 'M1', 'M2'):
        r = next(x for x in rows if x['split'] == 'dev' and x['domain'] == 'all' and x['model'] == family)
        require(f"{float(r['macro_f1']):.4f}" in paper, 'saved initial dev score: ' + family)
    interval = read_json('reference_results/evidence_selection/focused_development_intervals.json')['Wh_lr0.0003_minus_Wc_lr0.0003']
    require(f"{interval['difference']:.4f}" in paper and f"[{interval['ci95_percentile'][0]:.4f},{interval['ci95_percentile'][1]:.4f}]" in paper, 'saved Wh-Wc contrast and interval')
    rows = csv_rows('reference_results/episode_relations/nested_summary.csv')
    for family in ('Wh', 'Wg'):
        r = next(x for x in rows if x['model'] == family and float(x['target']) == .1)
        require(f"{float(r['macro_f1_mean']):.4f}" in paper, 'saved earlier nested score: ' + family)
    r = next(x for x in read_json('reference_results/episode_relations/paired_component_intervals.json') if x['left'] == 'E3_nonrel' and x['right'] == 'E3_rel' and x['target'] == .1)['metrics']['macro_f1']
    require(f"{r['difference']:.4f}" in paper and f"[{r['ci95_percentile'][0]:.4f},{r['ci95_percentile'][1]:.4f}]" in paper, 'saved historical relation-count contrast')
    r = next(x for x in read_json('reference_results/monitoring_selection/paired_intervals.json') if x['family'] == 'Wh' and x['target'] == .1)['metrics']['timely']
    require(f"{100*r['difference']:.2f}" in paper, 'saved monitoring-selection gain in percentage points')
    require('agent_error.monitoring.analysis' in guide, 'monitoring interval generation step retained')
    require('data/processed/manifest.json' in guide and 'copy_exact(source' in guide and "for split in ('train', 'dev')" in guide, 'safe baseline compatibility procedure documented')
    require('cache-only' in guide and 'frozen_shortlist.json' in guide and 'metric_version_manifest.json' in guide, 'historical prerequisite distinctions documented')
    require(read_json('configs/five_seed_robustness.json')['added_seeds'] == [470, 471], 'added seeds verified from frozen configuration')
    require('($470$ and $471$)' in paper, 'added seeds named in paper')
    require('samples---with $12$ extraction records left unreviewed---they' in paper, 'balanced Discussion dashes retained')
    require('$67$ automated verification tests passed' in paper, 'historical automated-test count retained')
    scope = read_json(plan['qualitative_review_scope'])
    require(scope['final_model_completed'] == 18 and scope['extraction_completed'] == 8 and scope['extraction_pending_blank_unreviewed'] == 12, 'unchanged review scope')
    report = {'result_groups': len(plan['groups']), 'unique_command_forms': len(commands),
              'module_parser_forms': parser_commands, 'setup_snippets_parsed': len(snippets),
              'checks': len(checks), 'commands_executed': False, 'metrics_recomputed': False,
              'test_payload_access': False, 'full_fresh_retraining_verified': False,
              'validation_scope': 'Static source/parser/path/hash checks and formatting saved aggregates only.'}
    (ROOT / 'build').mkdir(exist_ok=True)
    (ROOT / 'build/reproduction_map_checks.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
