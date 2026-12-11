"""Explainable review hints, not calibrated guarantees of correct tracking."""
from collections import defaultdict
import math


def review_intervals(tracking, reconstruction, fps):
    flagged = defaultdict(lambda: {'reasons':set(),'targets':set()})
    previous = {}
    for row in sorted(tracking,key=lambda r:(r['frame'],r.get('target_id','1'))):
        frame,name = row['frame'],row.get('target_id','1')
        reasons = []
        if row['mask_pixels']==0:
            reasons.append('Target mask missing')
        elif row['stability']<.5:
            reasons.append('Unstable target mask')
        if row['state']=='recovered':
            reasons.append('Target re-selected after loss')
        before = previous.get(name)
        if before and before['mask_pixels'] and row['mask_pixels'] and frame==before['frame']+1:
            ratio = row['mask_pixels']/before['mask_pixels']
            if ratio<.45 or ratio>2.2:
                reasons.append('Mask size changed suddenly')
            if row.get('box') and before.get('box'):
                a,b = row['box'],before['box']
                distance = math.hypot((a[0]+a[2]-b[0]-b[2])/2,(a[1]+a[3]-b[1]-b[3])/2)
                if distance>max(24,1.5*math.hypot(b[2]-b[0],b[3]-b[1])):
                    reasons.append('Mask position changed suddenly')
        previous[name] = row
        if reasons:
            flagged[frame]['reasons'].update(reasons)
            flagged[frame]['targets'].add(name)
    by_frame = defaultdict(list)
    for row in tracking:
        if row['mask_pixels'] and row.get('box'):
            by_frame[row['frame']].append(row)
    for frame,objects in by_frame.items():
        for i,left in enumerate(objects):
            for right in objects[i+1:]:
                a,b = left['box'],right['box']
                intersection = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                smaller = min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
                if intersection>.4*smaller:
                    flagged[frame]['reasons'].add('Selected objects overlap; check identities')
                    flagged[frame]['targets'].update([left.get('target_id','1'),right.get('target_id','1')])
    for row in reconstruction:
        if row['mask_pixels'] and row['fallback_pixels']/row['mask_pixels']>.5:
            flagged[row['frame']]['reasons'].add('Little observed background; filling may smear')
    intervals = []
    for frame,info in sorted(flagged.items()):
        if intervals and frame<=intervals[-1]['end_frame']+2:
            item = intervals[-1];item['end_frame']=frame
            item['reasons'] = sorted(set(item['reasons'])|info['reasons'])
            item['targets'] = sorted(set(item['targets'])|info['targets'])
        else:
            intervals.append({'start_frame':frame,'end_frame':frame,'seconds':round(frame/fps,3),
                              'reasons':sorted(info['reasons']),'targets':sorted(info['targets'])})
    return intervals
