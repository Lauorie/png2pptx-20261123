"""Discovery of missed regions, duplicates and coverage for FullImageRunner."""

from . import full_prompts as prompts
from .frames import Crop, scale_box
from .render import global_overlay
from .scene import save, now
from .full_pipeline_ownership import inventory, check_ownership, ownership_state


class DiscoverySteps:
    """Discovery of missed regions, duplicates and coverage for FullImageRunner."""

    def discover(self, record, depth):
        if depth > self.args.discovery_depth:
            record['status'] = 'depth_budget_exhausted'
            return []
        crop = self.make_crop(record['bbox_global_pixels'])
        tag = f'discovery/{record["id"]}'
        folder = self.folder / 'discovery' / (self.segment or 'initial') / record['id']
        folder.mkdir(parents=True)
        clean = crop.image(self.image)
        clean.save(folder / 'input.png')
        frame = crop.metadata(self.scene['image']['source_size'])
        save(folder / 'frame.json', frame)
        try:
            existing = list(self.scene['objects'])
            raw = self.call(
                'discovery',
                tag,
                prompts.discovery(frame, inventory(self.scene, crop), record['reason']),
                [('Clean crop chosen by coverage/discovery model', folder / 'input.png')],
                lambda r: prompts.check_discovery(r, crop, existing),
            )
            record.update(status='searched', request=self.request_path(tag), uncertain=raw['uncertain'], matches=[])
            ids = []
            for item in raw['objects']:
                if item['matches_existing'] is not None:
                    record['matches'].append(item)
                    continue
                ident = f'S{len(self.scene["objects"])+1:04d}'
                box = crop.to_global(item['bbox_2d'][:2]) + crop.to_global(item['bbox_2d'][2:])
                # Pixel center resize can place an edge-center fractionally beyond the global center interval.
                box = [max(0, min(v, self.image.size[i % 2] - 1)) for i, v in enumerate(box)]
                Crop.from_model(box, self.image.size)
                self.scene['objects'][ident] = {
                    'id': ident,
                    'label': item['label'],
                    'proposed_type': item['shape_type'],
                    'bbox_global_pixels': box,
                    'bbox_original_pixels': scale_box(box, self.image.size, self.scene['image']['source_size']),
                    'category': 'shape',
                    'origin': 'discovered',
                    'parent_id': item['parent_id'],
                    'status': 'required_pending',
                    'selected': True,
                    'attempted': False,
                    'export_enabled': False,
                    'history': [],
                    'provenance': {
                        'request': record['request'],
                        'local_id': item['local_id'],
                        'bbox_crop_pixels': item['bbox_2d'],
                        'frame': frame,
                        'reason': item['reason'],
                    },
                }
                ids.append(ident)
            record['new_candidate_ids'] = ids.copy()
            self.checkpoint()
            for sub in raw['subregions']:
                box = crop.to_global(sub['bbox_2d'][:2]) + crop.to_global(sub['bbox_2d'][2:])
                box = [max(0, min(v, self.image.size[i % 2] - 1)) for i, v in enumerate(box)]
                child = self.add_region(box, sub['reason'], record['id'])
                if Crop.from_model(box, self.image.size).box == crop.box:
                    child['status'] = 'nonshrinking_subregion'
                else:
                    ids += self.discover(child, depth + 1)
            self.checkpoint()
            return ids
        except Exception as exc:
            record.update(status='failed', error=str(exc))
            self.error(tag, exc)
            self.checkpoint()
            # Objects committed before a later subregion failure must still be processed.
            return [i for i in record.get('new_candidate_ids', []) if not self.scene['objects'][i]['attempted']]

    def add_region(self, box, reason, parent=None):
        record = {
            'id': f'R{len(self.scene["search_regions"])+1:04d}',
            'bbox_global_pixels': box,
            'reason': reason,
            'parent_region': parent,
            'status': 'pending',
        }
        self.scene['search_regions'].append(record)
        return record

    def apply_duplicate(self, pair, tag):
        keep, other = pair['keep'], pair['other']
        target = self.scene['objects'][keep]
        obj = self.scene['objects'][other]
        event = {'type': 'duplicate_candidate_proposal', 'request': tag, **pair}
        try:
            check_ownership(self.scene['objects'], other, keep, [])
            # Never suppress surviving geometry in favor of an owner with no geometry yet.
            ownership_state(self.scene)
            if not target['has_geometry_or_resolved_owner']:
                raise ValueError('Proposed keeper lacks resolved geometry')
            obj.update(duplicate_of=keep, represented_by=[], status='duplicate', export_enabled=False)
            obj['history'].append({'utc': now(), 'stage': 'coverage_duplicate', **event})
            event['status'] = 'applied'
        except Exception as exc:
            event.update(status='pending_adjudication', error=str(exc))
        self.scene['issues'].append(event)

    def coverage(self, round_index):
        tag = f'coverage/round_{round_index:02d}'
        folder = self.folder / 'coverage' / (self.segment or 'initial') / f'round_{round_index:02d}'
        folder.mkdir(parents=True)
        global_overlay(self.scene, self.image).save(folder / 'inventory_2048.png')
        items = inventory(self.scene)
        raw = self.call(
            'coverage',
            tag,
            prompts.coverage(self.image.size, items, round_index),
            [
                ('Image 1: clean global source', self.root / self.scene['image']['input']),
                ('Image 2: inventory and active geometry', folder / 'inventory_2048.png'),
            ],
            lambda r: prompts.check_coverage(r, self.image.size, [i['id'] for i in items]),
        )
        self.scene['coverage_checks'].append({'request': self.request_path(tag), **raw})
        for pair in raw['duplicate_candidates']:
            self.apply_duplicate(pair, tag)
        records = [self.add_region(r['bbox_2d'], r['reason']) for r in raw['missing_regions']]
        self.checkpoint()
        return records
