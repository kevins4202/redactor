"""Final-report Iterations 7, 9, and 10 on synthetic clips with exact masks and clean backgrounds.

Iteration 7: one joint multi-object removal vs. two single-object removals run back to back,
with the same first-frame boxes, SAM 2.1 Base+ tracker with recovery, mask expansion, and
reconstruction. An exact-mask ablation separates reconstruction from tracking.

Iteration 9: the midterm review signal (flag a frame when the target mask is empty), the
interface review warnings, and the warnings plus the size check, scored against frames where
the edited output actually fails (a visible target left uncovered, or a poorly rebuilt fill).

Iteration 10: the same tracked masks removed with and without complete_partial_masks.

Iteration 8 (box selection with a mask preview) has no benchmark. Ground truth is used only
for the first-frame boxes and for scoring. Results, figures, and videos are written to
benchmark_results/. Run from the repository root:

    python scripts/benchmark_final_iterations.py
"""
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tests'))
import cv2
import numpy as np
from tracking_fixtures import multi_object_sequence, synthetic_sequence
from redactor.reconstruction import BackgroundReconstructor, configure_threads
from redactor.recovery import complete_partial_masks
from redactor.review import review_intervals
from redactor.sam_backend import VideoSegmenter
from redactor.types import TargetPrompt, mask_box

KERNEL = np.ones((7, 7), np.uint8)  # the removal pipeline's 3-pixel expansion
MIN_VISIBLE = 30                    # truth pixels for a target to count as visible
EXPOSED = .10                       # uncovered share of a visible target that counts as a miss
BAD_FILL = 20.                      # masked RGB MAE (0-255) that counts as a bad fill
TOLERANCE = 2                       # frames; review intervals merge gaps of two frames
OUT = ROOT/'benchmark_results'


def clean_plate(frames, people):
    """Exact static background: per pixel, the median over frames where no person covers it."""
    stack = np.stack(frames).astype(np.float32)
    covered = np.stack(people)
    stack[covered] = np.nan
    plate = np.nanmedian(stack, axis=0)
    if not np.isfinite(plate).all():
        raise RuntimeError('Some background pixels are never visible')
    return plate.astype(np.uint8)


def multi_fixture():
    frames, truth = multi_object_sequence(count=60, occlusion=True)
    source = synthetic_sequence('translation', count=60)
    people = [(m > 0) | (cv2.flip(m, 1) > 0) for m in source.masks]
    return {'name': 'two pedestrians cross behind pillar', 'frames': frames, 'truth': truth,
            'plate': clean_plate(frames, people)}


def single_fixture(scenario, seed):
    sequence = synthetic_sequence(scenario, count=90, seed=seed)
    # Full silhouettes are needed for the plate; the occlusion truth excludes the pillar.
    full = synthetic_sequence('translation' if scenario == 'occlusion' else scenario, count=90, seed=seed)
    return {'name': f'{scenario}, seed {seed}', 'frames': sequence.frames, 'truth': {'target': sequence.masks},
            'plate': clean_plate(sequence.frames, [m > 0 for m in full.masks])}


def track(model, frames, prompts):
    shape = frames[0].shape[:2]
    names = [p.instance_id for p in prompts]
    masks = {name: [None]*len(frames) for name in names}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='final-iterations-') as directory:
        for i, frame in enumerate(frames):
            if not cv2.imwrite(str(Path(directory)/f'{i:06d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 100]):
                raise OSError('Failed to write a frame')
        for i, outputs in model.propagate_objects(directory, prompts, shape):
            for name, (mask, _) in outputs.items():
                masks[name][i] = mask
    log = sorted(model.tracking_log, key=lambda r: (r['frame'], r['target_id']))
    return masks, log, list(model.recovery_events), time.perf_counter()-started


def remove(frames, object_masks):
    """Exactly the CLI's reconstruction: union of every listed object's mask, 7x7 expansion."""
    union = [np.zeros(frames[0].shape[:2], np.uint8) for _ in frames]
    for masks in object_masks:
        union = [cv2.bitwise_or(u, m) for u, m in zip(union, masks)]
    expanded = [cv2.dilate(m, KERNEL) for m in union]
    model = BackgroundReconstructor(frames, expanded)
    output, rows = [], []
    for i in range(len(frames)):
        result = model.reconstruct(i)
        output.append(result.image)
        missing = int((expanded[i] > 0).sum())
        rows.append({'frame': i, 'mask_pixels': missing, 'observed_pixels': int(result.observed.sum()),
                     'fallback_pixels': missing-int(result.observed.sum())})
    return output, expanded, rows


def score_tracking(masks, truth):
    """Per-target IoU and uncovered share on frames where the target is visible."""
    report = {}
    for name, true_masks in truth.items():
        ious, uncovered = [], []
        for mask, actual in zip(masks[name], true_masks):
            actual = actual > 0
            if actual.sum() < MIN_VISIBLE:
                continue
            predicted = mask > 0
            ious.append(np.count_nonzero(predicted & actual)/np.count_nonzero(predicted | actual))
            uncovered.append(np.count_nonzero(actual & ~(cv2.dilate(mask, KERNEL) > 0))/np.count_nonzero(actual))
        report[name] = {'mean_iou': float(np.mean(ious)), 'mean_uncovered': float(np.mean(uncovered)),
                        'worst_uncovered': float(np.max(uncovered)), 'visible_frames': len(ious)}
    return report


def score_removal(output, truth, plate):
    """Error against the exact clean background where the people were visible."""
    errors, residual, per_frame = [], [], []
    for i, image in enumerate(output):
        region = np.zeros(plate.shape[:2], bool)
        for masks in truth.values():
            region |= masks[i] > 0
        if not region.any():
            per_frame.append(None)
            continue
        difference = np.abs(image.astype(np.int16)-plate.astype(np.int16))[region]
        errors.append(difference)
        residual.append(difference.max(axis=1) > 40)
        per_frame.append(float(difference.mean()))
    errors, residual = np.concatenate(errors), np.concatenate(residual)
    return {'masked_rgb_mae': float(errors.mean()), 'residual_person_share': float(residual.mean()),
            'worst_frame_mae': float(np.nanmax([v for v in per_frame if v is not None]))}, per_frame


def contact(frames_by_row, labels, indices, path):
    rows = []
    for frames, label in zip(frames_by_row, labels):
        tiles = [frames[i].copy() for i in indices]
        cv2.putText(tiles[0], label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        for tile, i in zip(tiles, indices):
            cv2.putText(tile, f'frame {i}', (6, 232), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


def iteration7(model):
    fixture = multi_fixture()
    frames, truth, plate = fixture['frames'], fixture['truth'], fixture['plate']
    prompts = {name: TargetPrompt(name, 0, box=mask_box(masks[0])) for name, masks in truth.items()}
    runs = {}

    masks, log, events, seconds = track(model, frames, list(prompts.values()))
    output, expanded, rows = remove(frames, list(masks.values()))
    removal, per_frame = score_removal(output, truth, plate)
    runs['joint'] = {'tracking': score_tracking(masks, truth), 'removal': removal, 'tracking_seconds': seconds,
                     'recovery_events': events, 'removal_per_frame_mae': per_frame}
    joint = {'masks': masks, 'log': log, 'rows': rows, 'output': output}

    outputs = {}
    for order in (['red', 'blue'], ['blue', 'red']):
        current, masks_by_target, seconds, events = frames, {}, 0., []
        for name in order:  # second pass tracks on the first pass's edited video
            masks, _, step_events, step_seconds = track(model, current, [prompts[name]])
            masks_by_target[name] = masks[name]
            current, _, _ = remove(current, [masks[name]])
            seconds += step_seconds
            events += [dict(e, pass_target=name) for e in step_events]
        removal, per_frame = score_removal(current, truth, plate)
        key = 'sequential_' + '_then_'.join(order)
        runs[key] = {'tracking': score_tracking(masks_by_target, truth), 'removal': removal,
                     'tracking_seconds': seconds, 'recovery_events': events, 'removal_per_frame_mae': per_frame}
        outputs[key] = current

    ablation = {}
    exact = {name: [m.copy() for m in masks] for name, masks in truth.items()}
    current = frames
    for name in ['red', 'blue']:
        current, _, _ = remove(current, [exact[name]])
    ablation['sequential_exact_masks'] = score_removal(current, truth, plate)[0]
    ablation['joint_exact_masks'] = score_removal(remove(frames, list(exact.values()))[0], truth, plate)[0]

    worst = int(np.nanargmax([np.nan if v is None else v for v in runs['sequential_red_then_blue']['removal_per_frame_mae']]))
    indices = sorted({10, 25, worst, 50})
    contact([frames, outputs['sequential_red_then_blue'], joint['output']],
            ['Input', 'Two single-object passes', 'Joint removal (Iteration 7)'], indices,
            OUT/'iteration7-multi-object.jpg')
    return {'fixture': fixture['name'], 'frames': len(frames), 'runs': runs,
            'fixed_mask_ablation': ablation, 'contact_sheet_frames': indices}, joint, fixture


def frame_failures(fixture, masks, output):
    """Frames where the edited video visibly fails: an exposed target or a bad fill."""
    truth, plate = fixture['truth'], fixture['plate']
    exposed, bad_fill = set(), set()
    for i in range(len(output)):
        for name, true_masks in truth.items():
            actual = true_masks[i] > 0
            if actual.sum() < MIN_VISIBLE:
                continue
            covered = cv2.dilate(masks[name][i], KERNEL) > 0
            if np.count_nonzero(actual & ~covered)/actual.sum() > EXPOSED:
                exposed.add(i)
        region = np.zeros(plate.shape[:2], bool)
        for name in truth:
            region |= cv2.dilate(masks[name][i], KERNEL) > 0
        if region.any() and np.abs(output[i].astype(np.int16)-plate.astype(np.int16))[region].mean() > BAD_FILL:
            bad_fill.add(i)
    return exposed, bad_fill


def midterm_flags(log):
    return {row['frame'] for row in log if row['mask_pixels'] == 0}


def new_flags(log, rows, fps=30., size_check=True):
    flagged = set()
    for interval in review_intervals(log, rows, fps, size_check=size_check):
        flagged.update(range(interval['start_frame'], interval['end_frame']+1))
    return flagged


def episodes(frames):
    runs = []
    for f in sorted(frames):
        if runs and f == runs[-1][-1]+1:
            runs[-1].append(f)
        else:
            runs.append([f])
    return runs


def score_flags(flagged, failures, total):
    near = lambda f, targets: any(abs(f-t) <= TOLERANCE for t in targets)
    caught_episodes = [run for run in episodes(failures) if any(near(f, flagged) for f in run)]
    return {'flagged_frames': len(flagged), 'review_load': len(flagged)/total,
            'failure_frames_caught': sum(f in flagged for f in failures),
            'failure_episodes': len(episodes(failures)), 'failure_episodes_caught': len(caught_episodes),
            'flags_near_a_failure': sum(near(f, failures) for f in flagged)}


FLAGGERS = {
    'midterm_mask_missing': lambda log, rows: midterm_flags(log),
    'interface_review_warnings': lambda log, rows: new_flags(log, rows, size_check=False),
    'with_size_check': lambda log, rows: new_flags(log, rows, size_check=True),
}
# The size-check threshold was chosen after inspecting the development clips only.
DEVELOPMENT_SEEDS, HELD_OUT_SEEDS = [581, 582, 583], [584, 585, 586, 587, 588, 589]


def iteration9(model, joint, multi):
    development = [(multi, joint['masks'], joint['log'], joint['rows'], joint['output'])]
    held_out = []
    for seeds, clips in [(DEVELOPMENT_SEEDS, development), (HELD_OUT_SEEDS, held_out)]:
        for scenario in ['translation', 'scale', 'occlusion']:
            for seed in seeds:
                fixture = single_fixture(scenario, seed)
                prompt = TargetPrompt('target', 0, box=mask_box(fixture['truth']['target'][0]))
                masks, log, _, _ = track(model, fixture['frames'], [prompt])
                output, _, rows = remove(fixture['frames'], [masks['target']])
                clips.append((fixture, masks, log, rows, output))
    return {'development': score_clips(development), 'held_out': score_clips(held_out)}, development, held_out


def score_clips(clips):
    per_clip, totals = [], {key: {} for key in FLAGGERS}
    for fixture, masks, log, rows, output in clips:
        exposed, bad_fill = frame_failures(fixture, masks, output)
        failures = exposed | bad_fill
        entry = {'clip': fixture['name'], 'frames': len(output), 'exposed_frames': sorted(exposed),
                 'bad_fill_frames': sorted(bad_fill)}
        for key, flagger in FLAGGERS.items():
            flagged = flagger(log, rows)
            entry[key] = dict(score_flags(flagged, failures, len(output)), flagged=sorted(flagged),
                              exposed_episodes_caught=score_flags(flagged, exposed, len(output))['failure_episodes_caught'],
                              bad_fill_episodes_caught=score_flags(flagged, bad_fill, len(output))['failure_episodes_caught'])
            for metric in ['flagged_frames', 'failure_frames_caught', 'failure_episodes', 'failure_episodes_caught',
                           'flags_near_a_failure', 'exposed_episodes_caught', 'bad_fill_episodes_caught']:
                totals[key][metric] = totals[key].get(metric, 0)+entry[key][metric]
        entry['exposed_episodes'] = len(episodes(exposed))
        entry['bad_fill_episodes'] = len(episodes(bad_fill))
        per_clip.append(entry)
    frames = sum(e['frames'] for e in per_clip)
    failure_frames = sum(len(set(e['exposed_frames']) | set(e['bad_fill_frames'])) for e in per_clip)
    for key, total in totals.items():
        total['review_load'] = total['flagged_frames']/frames
        total['frame_recall'] = total['failure_frames_caught']/max(1, failure_frames)
        total['episode_recall'] = total['failure_episodes_caught']/max(1, total['failure_episodes'])
        total['precision'] = total['flags_near_a_failure']/max(1, total['flagged_frames'])
    return {'clips': len(per_clip), 'frames': frames, 'failure_frames': failure_frames,
            'exposed_episodes': sum(e['exposed_episodes'] for e in per_clip),
            'bad_fill_episodes': sum(e['bad_fill_episodes'] for e in per_clip),
            'totals': totals, 'per_clip': per_clip}


def score_completion(fixture, masks, output):
    """Exposed frames, removal error, and background erased away from any person."""
    truth, plate = fixture['truth'], fixture['plate']
    uncovered, extra, exposed = [], [], set()
    for i in range(len(output)):
        people = np.zeros(plate.shape[:2], bool)
        removed = np.zeros(plate.shape[:2], bool)
        for name, true_masks in truth.items():
            actual = true_masks[i] > 0
            people |= actual
            covered = cv2.dilate(masks[name][i], KERNEL) > 0
            removed |= covered
            if actual.sum() < MIN_VISIBLE:
                continue
            share = np.count_nonzero(actual & ~covered)/actual.sum()
            uncovered.append(share)
            if share > EXPOSED:
                exposed.add(i)
        near = cv2.dilate(people.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        extra.append(np.count_nonzero(removed & ~near)/removed.size)
    return {'mean_uncovered': float(np.mean(uncovered)), 'exposed_frames': sorted(exposed),
            'extra_area_share': float(np.mean(extra)), **score_removal(output, truth, plate)[0]}


def iteration10(development, held_out):
    """Remove the Iteration 9 tracked masks again after completing partial re-detections."""
    report, multi_output = {}, None
    for split, clips in [('development', development), ('held_out', held_out)]:
        per_clip = []
        for fixture, masks, log, _, output in clips:
            completed, events = complete_partial_masks(fixture['frames'], masks, log)
            fixed, _, _ = remove(fixture['frames'], list(completed.values()))
            per_clip.append({'clip': fixture['name'], 'completion_events': events,
                             'tracked': score_completion(fixture, masks, output),
                             'completed': score_completion(fixture, completed, fixed)})
            if multi_output is None:
                multi_output = (fixture, output, fixed)
        summary = {key: {'exposed_frames': sum(len(c[key]['exposed_frames']) for c in per_clip),
                         'residual_person_share': float(np.mean([c[key]['residual_person_share'] for c in per_clip])),
                         'masked_rgb_mae': float(np.mean([c[key]['masked_rgb_mae'] for c in per_clip])),
                         'extra_area_share': float(np.mean([c[key]['extra_area_share'] for c in per_clip]))}
                   for key in ['tracked', 'completed']}
        report[split] = dict(summary, clips=len(per_clip), per_clip=per_clip,
                             frames=sum(len(c[0]['frames']) for c in clips),
                             clips_changed=sum(bool(c['completion_events']) for c in per_clip))
    fixture, joint, fixed = multi_output
    contact([fixture['frames'], joint, fixed],
            ['Input', 'Joint removal (Iteration 7)', 'With mask completion (Iteration 10)'],
            [40, 45, 50, 55], OUT/'iteration10-multi-object.jpg')
    return report, multi_output


def write_video(frames, path, fps=15):
    if shutil.which('ffmpeg') is None:
        print('FFmpeg not found, skipping', path.name, flush=True)
        return
    h, w = frames[0].shape[:2]
    command = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}',
               '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
               '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()


def write_videos(fixture, joint, fixed):
    def label(image, text):
        image = image.copy()
        cv2.putText(image, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
        return image
    write_video(fixture['frames'], OUT/'two-pedestrians-input.mp4')
    write_video(joint, OUT/'two-pedestrians-iteration7-joint-removal.mp4')
    write_video(fixed, OUT/'two-pedestrians-iteration10-completion.mp4')
    write_video([np.vstack([label(a, 'Input'), label(b, 'Joint removal (Iteration 7)'),
                            label(c, 'With mask completion (Iteration 10)')])
                 for a, b, c in zip(fixture['frames'], joint, fixed)], OUT/'two-pedestrians-comparison.mp4')


def main():
    configure_threads()
    cv2.setRNGSeed(581)
    report = {'platform': platform.platform(), 'protocol': __doc__.strip(),
              'thresholds': {'min_visible_pixels': MIN_VISIBLE, 'exposed_share': EXPOSED,
                             'bad_fill_mae': BAD_FILL, 'flag_tolerance_frames': TOLERANCE}}
    OUT.mkdir(exist_ok=True)
    model = VideoSegmenter()
    report['model'] = model.metadata
    try:
        report['iteration7'], joint, multi = iteration7(model)
        print(json.dumps({k: {'tracking': v['tracking'], 'removal': v['removal']}
                          for k, v in report['iteration7']['runs'].items()}, indent=1), flush=True)
        print('ablation', json.dumps(report['iteration7']['fixed_mask_ablation']), flush=True)
        report['iteration9'], development, held_out = iteration9(model, joint, multi)
        for split, result in report['iteration9'].items():
            print(split, {k: result[k] for k in ['clips', 'frames', 'failure_frames', 'exposed_episodes']}, flush=True)
            for key, total in result['totals'].items():
                print(' ', key, {k: round(v, 3) if isinstance(v, float) else v for k, v in total.items()}, flush=True)
    finally:
        model.close()
    report['iteration10'], (fixture, joint_output, fixed) = iteration10(development, held_out)
    for split in ['development', 'held_out']:
        result = report['iteration10'][split]
        print('iteration10', split, {k: result[k] for k in ['clips', 'frames', 'clips_changed']},
              {key: result[key] for key in ['tracked', 'completed']}, flush=True)
    write_videos(fixture, joint_output, fixed)
    report['complete'] = True
    (OUT/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    print('wrote', OUT, flush=True)


if __name__ == '__main__':
    main()
