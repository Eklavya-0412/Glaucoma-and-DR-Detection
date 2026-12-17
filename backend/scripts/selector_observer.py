"""Post hoc sensitivity to observer choice on the same 20 original images."""
from scripts.evaluate_selector import (OUT, pd, DATASETS, load_working_image, extract_roi,
                                       load_mask, segment_vessels, METHODS, pixel_metrics)

native = pd.read_csv(OUT/'native.csv').set_index('image')
records = DATASETS['stare'].records()
rows = []
for image, row in native.iterrows():
    rec = records[image]
    rgb = load_working_image(rec.path).rgb
    roi = extract_roi(rgb)
    vk = load_mask(rec.annotations['vessel_vk'], roi.valid.shape)
    for method in (*METHODS, 'adaptive'):
        v = segment_vessels(rgb, roi.valid, int(roi.mask.sum()),
                            enhancement=row.selected if method=='adaptive' else method)
        scores = pixel_metrics(v.mask, vk, roi.valid, v.response)
        scores['f1'] = scores['dice'] = 2*scores['TP']/(2*scores['TP']+scores['FP']+scores['FN'])
        rows.append(dict(image=image,method=method,**scores))
data=pd.DataFrame(rows)
data.to_csv(OUT/'observer_vk.csv',index=False)
s=data.pivot(index='image',columns='method',values='f1')
print(s.mean(),(s.adaptive-s.clahe).describe())
