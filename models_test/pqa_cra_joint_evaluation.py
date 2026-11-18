"""Shared bounded, ordered evaluation for O source validation and target workers."""


def evaluate_model(state,engine,loader,output,expected,*,history_scores=None,epoch0=False,
                   progress=None,common_evaluation=False):
    """Evaluate one forward pass; opt into common target metrics alongside history.

    Source validation deliberately leaves ``common_evaluation=False`` so source
    checkpoint selection retains its original protocol and numerical meaning.
    """
    import torch
    from fusion_ablation_utils import path_key,write_csv
    from pqa_cra_joint_utils import CONDITIONS
    from rma_utils import MetricsBuffer,cleanup,save_tables
    from test import prompt_association
    pixels,images,score_rows=[],[],[]
    common=None
    if common_evaluation:
        from pqa_common_metrics import CommonMetrics
        common=CommonMetrics(state.config.test_data_path,output,CONDITIONS,image_size=518)
        if state.config.image_size!=518:
            raise ValueError('O common target evaluation requires the locked 518 input/grid.')
    category_paths=[]
    buffer,count,closed=None,0,set()
    engine.set_training(False)
    def flush():
        if common is not None:
            import numpy as np
            def predictions():
                for name in CONDITIONS:
                    # The equality of these final maps is checked in every
                    # batch below. Avoid sorting their identical pixels twice.
                    maps=None if name=='O_full' else np.stack([v.numpy() for v in buffer.maps[name]])
                    yield name,maps,np.asarray([float(v) for v in buffer.scores[name]])
            common.add_category(buffer.category,category_paths,buffer.labels,predictions(),
                expected_masks=[v.numpy() for v in buffer.masks],pixel_aliases={'O_full':'O_dual'})
        p,i=buffer.finish(state.device);pixels.extend(p);images.extend(i)
        category_paths.clear()
        save_tables(output,pixels,images);cleanup()
    with torch.no_grad():
        for step,items in enumerate(loader,1):
            if progress:progress(step,count)
            features,patches=state.model.encode_image(items['img'].to(state.device),state.config.features_list,DPAM_layer=20)
            pf,pp=prompt_association(*state.memory,items['cls_name'])
            pf,pp=pf.to(state.device),[v.to(state.device) for v in pp]
            maps,scores=engine.predict(features,patches,pf,pp,items['img_path'])
            if set(maps)!=set(CONDITIONS) or set(scores)!=set(CONDITIONS):
                raise ValueError('Unexpected O evaluation conditions.')
            if any(v.shape!=items['img_mask'][:,0].shape or not torch.isfinite(v).all() for v in maps.values()):
                raise ValueError('Invalid O localization shape/values.')
            if any(v.shape!=(len(items['cls_name']),) or not torch.isfinite(v).all() for v in scores.values()):
                raise ValueError('Invalid O image score shape/values.')
            if not torch.equal(maps['O_dual'],maps['O_full']):
                raise ValueError('O output modes must use the identical localization map.')
            if not torch.equal(scores['O_dual'],scores['K_dual']):
                raise ValueError('O_dual must preserve the actual frozen K donor score.')
            if epoch0:engine.check_epoch0_outputs(maps,scores)
            for i,category in enumerate(items['cls_name']):
                if count>=len(expected):raise ValueError('Extra O evaluation query.')
                row,path,label=expected[count],items['img_path'][i],int(items['anomaly'][i])
                if (category!=row['Category'] or path_key(path)!=path_key(row['Image Path'])
                    or label!=int(row['Sample Type']=='Anomaly')):
                    raise ValueError('O query order, identity or label differs from locked manifest.')
                if history_scores is not None and abs(float(scores['K_dual'][i])-float(history_scores[count]['K_dual']))>1e-6:
                    raise ValueError('Frozen K score differs from historical K-dual score.')
                if buffer is None or category!=buffer.category:
                    if buffer is not None:flush();closed.add(buffer.category)
                    if category in closed:raise ValueError('O categories must be contiguous.')
                    buffer=MetricsBuffer(category,conditions=CONDITIONS)
                buffer.append(items['img_mask'][i,0]>.5,label,maps,scores,i)
                category_paths.append(path)
                score_rows.append(dict(Category=category,**{'Image Path':path},Label=label,
                    **{name:float(scores[name][i]) for name in CONDITIONS}))
                count+=1
            del features,patches,pf,pp,maps,scores
    if buffer is None or count!=len(expected):raise ValueError('Incomplete O query coverage.')
    flush()
    rows=save_tables(output,pixels,images)
    write_csv(output/'image_scores.csv',list(score_rows[0]),score_rows)
    if common is not None:common.finish()
    engine.check_integrity()
    return rows
