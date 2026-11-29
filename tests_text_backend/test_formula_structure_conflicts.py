"""A text unit turned into a formula is read again only when its sub/superscripts disagree.

The check parses formulas with the text backend, so it runs against that tree.
"""

from copy import deepcopy

from full_recovery.text_diagnostic_repair import formula_structure_conflicts


def test_text_formula_switch_with_script_disagreement_is_reread_not_rewritten():
    row = {
        'id': 'unit',
        'kind': 'text',
        'text': 'q7',
        'runs': [{'text': 'q', 'script': 'normal'}, {'text': '7', 'script': 'sub'}],
    }
    same = {'unit': [{**row, 'kind': 'formula', 'latex': 'q_{7}'}]}
    wrong = {'unit': [{**row, 'kind': 'formula', 'latex': 'q^{7}'}]}
    before = deepcopy((row, same, wrong))
    assert not formula_structure_conflicts([row], same)
    assert [r['id'] for r in formula_structure_conflicts([row], wrong)] == ['unit']
    assert (row, same, wrong) == before


def test_literal_text_to_formula_without_scripts_does_not_add_reread():
    row = {'id': 'unit', 'kind': 'text', 'text': 'AB', 'runs': [{'text': 'AB', 'script': 'normal'}]}
    assert not formula_structure_conflicts([row], {'unit': [{**row, 'kind': 'formula', 'latex': r'\mathrm{AB}'}]})
    assert formula_structure_conflicts([row], {'unit': [{**row, 'kind': 'formula', 'latex': r'A\overline{B}'}]})
