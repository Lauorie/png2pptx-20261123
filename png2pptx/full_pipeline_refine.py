"""Planning, local checks and refinement of the candidates of FullImageRunner."""

from . import full_prompts as prompts
from .pipeline import digest
from .render import candidate_overlay, local_overlay
from .scene import save, now
from .full_pipeline_ownership import inventory, apply_full_refinement


class RefinementSteps:
    """Planning, local checks and refinement of the candidates of FullImageRunner."""

    def plan(self, ids, round_name):
        crops = {}
        all_items = inventory(self.scene)
        if getattr(self.args, 'resume', False):
            for previous in self.scene['crop_plans']:
                for region in previous['regions']:
                    for ident in region['target_ids']:
                        if ident in ids:
                            crops[ident] = self.make_crop(region['bbox_2d'])
            if crops:
                self.scene['issues'].append(
                    {
                        'type': 'reused_crop_proposals',
                        'segment': self.segment,
                        'target_ids': list(crops),
                        'note': 'Existing model-selected global boxes reused; actual crop resize uses current policy.',
                    }
                )
        missing = [ident for ident in ids if ident not in crops]
        for start in range(0, len(missing), self.args.plan_batch_size):
            batch_ids = missing[start : start + self.args.plan_batch_size]
            targets = [i for i in all_items if i['id'] in batch_ids]
            tag = f'{round_name}/plan/batch_{start//self.args.plan_batch_size:03d}'
            try:
                raw = self.call(
                    'plan',
                    tag,
                    prompts.full_plan(
                        self.image.size,
                        targets,
                        all_items,
                        getattr(self.args, 'crop_scale', None),
                        getattr(self.args, 'crop_max_edge', 2048),
                    ),
                    [('Clean global input; crop coordinates use this frame', self.root / self.scene['image']['input'])],
                    lambda r: prompts.check_full_plan(r, targets, self.image.size),
                )
                self.scene['crop_plans'].append({'tag': tag, **raw})
                for region in raw['regions']:
                    for ident in region['target_ids']:
                        crops[ident] = self.make_crop(region['bbox_2d'])
            except Exception as exc:
                self.error(tag, exc)
                # Safe fallback still attempts every target. The model may request a better crop itself.
                for ident in batch_ids:
                    crops[ident] = self.make_crop([0, 0, self.image.width - 1, self.image.height - 1])
                self.scene['issues'].append(
                    {
                        'type': 'plan_fallback',
                        'target_ids': batch_ids,
                        'fallback': 'full clean image; target may request model-selected context',
                    }
                )
            self.checkpoint()
        if set(crops) != set(ids):
            raise AssertionError('Planning dropped required targets')
        return crops

    def candidate_context(self, ident, crop):
        o = self.scene['objects'][ident]
        box = o['bbox_global_pixels']
        local_box = crop.to_local(box[:2]) + crop.to_local(box[2:])
        candidate = {
            'id': ident,
            'label': o['label'],
            'proposed_type': o['proposed_type'],
            'bbox_in_crop_input_pixels': local_box,
            'bbox_in_global_input_pixels': box,
            'bbox_warning': 'Fallible identity hint, possibly outside crop; clean pixels establish geometry.',
        }
        peers = [i for i in inventory(self.scene, crop) if i['id'] != ident]
        return candidate, peers

    def check_object(self, ident, crop, folder, tag_base):
        """Transport/schema retries stay in the check stage and preserve fitted geometry."""
        o = self.scene['objects'][ident]
        candidate, peers = self.candidate_context(ident, crop)
        frame = crop.metadata(self.scene['image']['source_size'])
        for retry in range(self.args.error_retries + 1):
            tag = f'{tag_base}/retry_{retry:02d}'
            try:
                review = self.call(
                    'check',
                    tag,
                    prompts.local_check(
                        ident,
                        frame,
                        o['shape_type'],
                        o.get('represented_by', []),
                        candidate,
                        [i for i in peers if i['id'] in o.get('represented_by', [])],
                    ),
                    [
                        ('Image 1: clean local crop', folder / 'input.png'),
                        ('Image 2: fitted local geometry', folder / 'geometry_overlay.png'),
                    ],
                    lambda r: prompts.validate(r, prompts.local_check_schema(ident)),
                )
                o['history'].append(
                    {'utc': now(), 'stage': 'local_geometry_check', 'request': self.request_path(tag), **review}
                )
                o['status'] = {
                    'accept': 'accepted_by_model',
                    'revise': 'needs_revision',
                    'reject': 'rejected_by_model',
                }[review['decision']]
                if review['decision'] == 'reject':
                    o['export_enabled'] = False
                self.checkpoint()
                return review
            except Exception as exc:
                self.error(tag, exc, ident)
                o['history'].append(
                    {
                        'utc': now(),
                        'stage': 'local_geometry_check_error',
                        'request': self.request_path(tag),
                        'error': str(exc),
                    }
                )
                self.checkpoint()
        o['status'] = 'failed_with_diagnostic_fit'
        self.checkpoint()
        return None

    def recheck_existing(self, ident):
        o = self.scene['objects'][ident]
        frame = self.scene['points'][o['active_point_ids'][0]]['provenance']['crop']
        box = frame['crop_bounds_global_half_open']
        crop = self.make_crop([box[0], box[1], box[2] - 1, box[3] - 1])
        folder = self.folder / 'objects' / ident / f'recheck_{self.segment}'
        folder.mkdir(parents=True)
        clean = crop.image(self.image)
        clean.save(folder / 'input.png')
        save(folder / 'frame.json', crop.metadata(self.scene['image']['source_size']))
        local_overlay(self.scene, ident, crop, clean).save(folder / 'geometry_overlay.png')
        print(f'{self.case} {ident}: recheck existing geometry only', flush=True)
        review = self.check_object(ident, crop, folder, f'local_check/{ident}/resume_existing')
        if review and review['decision'] == 'revise':
            self.refine(ident, crop, initial_feedback=review)

    def refine(self, ident, crop, initial_feedback=None):
        o = self.scene['objects'][ident]
        o.update(attempted=True, status='processing')
        self.checkpoint()
        feedback = initial_feedback
        contexts = 0
        corrections = 0
        errors = 0
        old_attempts = [
            int(p.name.split('_')[-1])
            for p in (self.folder / 'objects' / ident).glob('attempt_*')
            if p.is_dir() and p.name.split('_')[-1].isdigit()
        ]
        attempt = max(old_attempts, default=-1) + 1
        while True:
            current = attempt
            attempt += 1
            folder = self.folder / 'objects' / ident / f'attempt_{current:02d}'
            folder.mkdir(parents=True)
            tag = f'refine/{ident}/attempt_{current:02d}'
            try:
                clean = crop.image(self.image)
                clean.save(folder / 'input.png')
                candidate, peers = self.candidate_context(ident, crop)
                other_ids = [i['id'] for i in peers]
                candidate_overlay(clean, candidate['bbox_in_crop_input_pixels'], ident).save(
                    folder / 'candidate_overlay.png'
                )
                frame = crop.metadata(self.scene['image']['source_size'])
                save(folder / 'frame.json', frame)
                raw = self.call(
                    'refine',
                    tag,
                    prompts.full_refine(candidate, frame, peers, feedback),
                    [
                        ('Image 1: clean crop; output local points', folder / 'input.png'),
                        ('Image 2: approximate target hint, same crop alignment', folder / 'candidate_overlay.png'),
                    ],
                    lambda r: prompts.check_full_refine(r, ident, crop, other_ids),
                )
                provenance = {
                    'request': self.request_path(tag),
                    'crop': frame,
                    'source_sha256': digest(folder / 'input.png'),
                    'response_sha256': digest(self.clients['refine'].root / self.call_tag(tag) / 'response_0.json'),
                }
                apply_full_refinement(self.scene, ident, raw, crop, provenance)
                o = self.scene['objects'][ident]
                self.checkpoint()
                print(f'{self.case} {ident} attempt {current}: {raw["decision"]}', flush=True)
                if raw['decision'] == 'needs_context':
                    if contexts >= self.args.context_rounds:
                        o['status'] = 'context_budget_exhausted'
                        break
                    next_crop = self.make_crop(raw['suggested_global_crop'])
                    if next_crop.box == crop.box:
                        o['status'] = 'unresolved_repeated_context'
                        break
                    contexts += 1
                    crop = next_crop
                    feedback = {'reason': raw['reason'], 'uncertain': raw['uncertain']}
                    continue
                if raw['decision'] != 'refined':
                    break
                save(folder / 'fitted_object.json', o)
                local_overlay(self.scene, ident, crop, clean).save(folder / 'geometry_overlay.png')
                review = self.check_object(ident, crop, folder, f'local_check/{ident}/attempt_{current:02d}')
                if review is None or review['decision'] != 'revise' or corrections >= self.args.correction_rounds:
                    break
                corrections += 1
                feedback = review
                self.checkpoint()
                continue
            except Exception as exc:
                self.error(tag, exc, ident)
                o = self.scene['objects'][ident]
                if errors < self.args.error_retries:
                    errors += 1
                    feedback = {
                        'execution_error': str(exc),
                        'instruction': 'Return a complete valid response; resolve the stated contract/ownership issue from supplied pixels.',
                    }
                    self.checkpoint()
                    continue
                o['status'] = 'failed_with_diagnostic_fit' if o.get('fit') and o.get('export_enabled') else 'failed'
                break
        self.checkpoint()
