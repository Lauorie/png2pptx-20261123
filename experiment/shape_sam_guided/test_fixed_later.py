"""More contracts of the fixed SAM evidence (split from test_fixed)."""

import unittest

from core import read
import test_guidance
from shape_integration.sam_fixed import FixedSamEvidence
from shape_integration.fitting.coverage import review as coverage_review
import test_fixed


class FixedLaterTests(unittest.TestCase):
    setUp = test_guidance.GuidanceTests.setUp
    tearDown = test_guidance.GuidanceTests.tearDown
    _object_run = test_fixed.FixedTests._object_run

    def test_coverage_can_recover_a_registered_target_with_no_successful_geometry(self):
        self.source.save(self.root / 'source.png')
        self.source.save(self.root / 'fit_overlay.png')
        target = {**self.candidate, 'bbox_2d': [60, 20, 140, 80]}
        provider = FixedSamEvidence([self.group])
        empty = {**target, 'fitted_bbox_2d': None}
        self.assertEqual(provider._unrepresented([0, 0, 200, 100], [empty])[1], 1)
        item = {
            'id': 'fixture',
            'original': 'source.png',
            'input': 'source.png',
            'source_size': [200, 100],
            'input_size': [200, 100],
            'source_sha256': 'fixture',
        }
        scene = {'objects': {target['id']: {'state': 'unresolved', 'part_keys': []}}, 'parts': {}}

        class Runtime:
            spatial_evidence = provider
            config = {'model_conflict_review': False}

            def call(inner, root, tag, system, prompt, images, validator, budget):
                self.assertIsNone(prompt['object_states'][0]['fitted_bbox_pixels'])
                self.assertFalse(prompt['object_states'][0]['has_fitted_geometry'])
                self.assertNotIn('state', prompt['object_states'][0])
                self.assertIn('empty-fit replacements', prompt['task'])
                return validator(
                    {
                        'status': 'complete',
                        'new_objects': [
                            {
                                'label': 'visible outer panel',
                                'kind': 'rectangle',
                                'bbox_2d': [60, 20, 140, 80],
                                'reason': 'The registered target has no rendered geometry',
                            }
                        ],
                        'possible_duplicates': [],
                        'uncertain': [],
                        'sam_decisions': [
                            {
                                'sam_id': 'S1',
                                'action': 'add',
                                'target': 0,
                                'reason': 'Source confirms the missing frame',
                            }
                        ],
                    }
                )

        result = coverage_review(
            scene,
            item,
            self.root,
            self.root / 'coverage_empty',
            Runtime(),
            {'max_new_candidates_per_round': 8, 'coverage_max_tokens': 1000},
            [target],
            [],
            0.85,
            0,
        )
        self.assertEqual(len(result['new_objects']), 1)

    def test_unresolved_critic_does_not_mean_geometry_is_absent_in_coverage(self):
        self.source.save(self.root / 'source.png')
        target = {**self.candidate, 'bbox_2d': [60, 20, 140, 80], 'fitted_bbox_2d': [60, 20, 140, 80]}
        provider = FixedSamEvidence([self.group])
        prompt, _ = provider.coverage(
            {'task': '', 'object_states': [{'id': target['id'], 'state': 'unresolved'}]},
            [('source', self.root / 'source.png')],
            {'source_size': [200, 100], 'input_size': [200, 100]},
            [target],
            self.root,
        )
        self.assertTrue(prompt['object_states'][0]['has_fitted_geometry'])
        self.assertNotIn('state', prompt['object_states'][0])
        self.assertIsNotNone(prompt['object_states'][0]['fitted_bbox_pixels'])

    def test_sam_check_precedes_original_critic_once_and_shares_revision_budget(self):
        result, calls, prompts = self._object_run()
        self.assertEqual(calls, ['observe', 'sam_check', 'check', 'observe', 'check'])
        self.assertEqual(result['corrections'], 1)
        sam_prompt = next(p for t, p in prompts if t == 'sam_check')
        self.assertEqual(len(sam_prompt['extent_comparison']['fit_minus_sam_left_top_right_bottom']), 4)
        checks = [p for t, p in prompts if t == 'check']
        self.assertIn('preliminary_sam_findings', checks[0])
        self.assertNotIn('sam_auxiliary_evidence', checks[0])
        self.assertNotIn('preliminary_sam_findings', checks[1])
        self.assertFalse(read(self.root / 'object/revision_00/inspection.json')['sample_points_shown'])
        self.assertEqual(checks[0]['version'], 'shape_integration.fit_check.9')

    def test_original_critic_can_dismiss_incorrect_sam_findings(self):
        result, calls, _ = self._object_run(final_decision='accept')
        self.assertEqual(calls, ['observe', 'sam_check', 'check'])
        self.assertEqual(result['state'], 'accepted_by_model')
        self.assertEqual(result['corrections'], 0)

    def test_context_recovery_does_not_skip_sam_check_before_first_critic(self):
        result, calls, _ = self._object_run(final_decision='accept', needs_context=True)
        self.assertEqual(calls, ['observe', 'plan', 'observe', 'sam_check', 'check'])
        self.assertEqual(result['context_rounds'], 1)
        self.assertEqual(result['corrections'], 0)

    def test_original_critic_retains_sam_measurement_after_precheck_and_revision(self):
        _, calls, prompts = self._object_run(mode='critic')
        self.assertEqual(calls, ['observe', 'sam_check', 'check', 'observe', 'check'])
        for tag, prompt in prompts:
            if tag in {'sam_check', 'check'}:
                self.assertIn('sam_auxiliary_evidence', prompt)
                self.assertIn('extent_comparison', prompt)
        preliminary = next(p for t, p in prompts if t == 'sam_check')
        self.assertEqual(preliminary['version'], 'shape_integration.sam_precheck.1')
        self.assertEqual(len(preliminary['checks']), 2)


if __name__ == '__main__':
    unittest.main()
