import numpy as np
import pytest
from redactor.selection import select_targets, target_spec
from redactor.review import review_intervals


def test_box_coordinates_match_preview_and_source_resolution():
    frame = np.zeros((298,640,3),np.uint8)
    spec={'coordinate_space':'pixels','targets':[{'id':'a','box':[232,108,1160,540]}, {'id':'b','box':[1392,216,2088,864]}]}
    prompts,_,normalized=select_targets(frame,(1080,2320),spec)
    repeated,_,_=select_targets(frame,(1080,2320),normalized)
    assert np.allclose(prompts[0].box,[64,29.8,320,149])
    assert all(np.allclose(a.box,b.box) for a,b in zip(prompts,repeated))


@pytest.mark.parametrize('targets',[
 [{'id':'a','box':[0,0,1,1]},{'id':'a','box':[0,0,1,1]}],
 [{'id':'a','box':[0,0,float('nan'),1]}],
 [{'id':'a','box':[0,0,2,1]}],
 [{'id':'a','box':[.5,0,.4,1]}],[]])
def test_invalid_selections_rejected(targets):
    with pytest.raises(ValueError):target_spec({'coordinate_space':'normalized','targets':targets})


def test_review_groups_warnings_and_keeps_the_target_ids():
    tracking=[{'frame':i,'target_id':name,'mask_pixels':0 if name=='blue' and i in [2,3] else 100,
               'stability':1.,'state':'recovered' if name=='blue' and i==4 else 'tracking','box':[0,0,10,10] if name=='red' else [20,0,30,10]}
              for i in range(6) for name in ['red','blue']]
    rows=[{'frame':5,'mask_pixels':100,'fallback_pixels':90}]
    intervals=review_intervals(tracking,rows,10)
    assert len(intervals)==1 and intervals[0]['start_frame']==2 and intervals[0]['end_frame']==5
    assert intervals[0]['targets']==['blue'] and intervals[0]['seconds']==.2
    assert 'Target mask missing' in intervals[0]['reasons']
    assert any('background' in reason for reason in intervals[0]['reasons'])


def size_track(after_loss):
    sizes = [1000]*12 + [0]*4 + after_loss
    return [{'frame':i,'target_id':'a','mask_pixels':size,'stability':1. if size else 0.,
             'state':'tracking' if size else 'missing','box':[0,0,10,10]} for i,size in enumerate(sizes)]


def test_size_check_flags_a_re_detected_mask_that_levels_off_too_small():
    from redactor.review import partial_after_loss
    # Grows out of the occluder, then stays at 80% of the selected size.
    flagged = partial_after_loss(size_track([300, 600, 800, 800, 800, 800, 800, 800]))
    assert sorted(flagged) == [22, 23]  # after five near-constant frames (18-22)
    # Comes back to full size: no warning, even while it was still growing.
    assert not partial_after_loss(size_track([300, 600, 800, 950, 1000, 1000, 1000, 1000]))
    # Gradual shrinking without any loss is a scale change, not a partial mask.
    shrinking = [{'frame':i,'target_id':'a','mask_pixels':1000-20*i,'stability':1.,'state':'tracking',
                  'box':[0,0,10,10]} for i in range(40)]
    assert not partial_after_loss(shrinking)
    reasons = review_intervals(size_track([800]*8), [], 30, size_check=True)[-1]['reasons']
    assert 'Re-detected mask smaller than the selected object' in reasons
