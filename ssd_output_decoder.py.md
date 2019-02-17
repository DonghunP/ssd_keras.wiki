디코딩이 되면, 두단계를 거친다.   
1. Confidence thresholding  
2. 비최대억제(nms)  
`y_pred_decoded_raw[:,:,[-2,-1]]`는 dw = exp(dw * v3) * w 를 계산한다.  
`y_pred_decoded_raw[:,:,[-4,-3]]`는 dx = dx * w * v1 + x 를 계산한다.  
dy, dh 계산하는 부분이 안보여서 조금 이상하다.  
```python
def decode_detections(y_pred,  
                      confidence_thresh=0.01,
                      iou_threshold=0.45,
                      top_k=200,
                      input_coords='centroids',
                      normalize_coords=True,
                      img_height=None,
                      img_width=None,
                      border_pixels='half'):
'''
y_pred : [one-hot vector for the classes, 4 predicted coordinate offsets, 4 anchor box coordinates, 4 variances]  
top_k : nms를 거친 이후에 남아있을 가장 점수가 높은 예측 박스들의 갯수 
  
Retruns  
배치 사이즈 만큼의 길이를 가진 파이썬 list 반환. shape = `배치사이즈 * (boxes, 6)`, 6개의 element는 각각 `[class_id, confidence, xmin, ymin, xmax, ymax]` 값을 가진다.    
'''  
 # 1: Convert the box coordinates from the predicted anchor box offsets to predicted absolute coordinates

    if input_coords == 'centroids':
        y_pred_decoded_raw[:,:,[-2,-1]] = np.exp(y_pred_decoded_raw[:,:,[-2,-1]] * y_pred[:,:,[-2,-1]])  
 # exp(ln(w(pred)/w(anchor)) / w_variance * w_variance) == w(pred) / w(anchor), exp(ln(h(pred)/h(anchor)) / h_variance * h_variance) == h(pred) / h(anchor)  
        y_pred_decoded_raw[:,:,[-2,-1]] *= y_pred[:,:,[-6,-5]]  
 # (w(pred) / w(anchor)) * w(anchor) == w(pred), (h(pred) / h(anchor)) * h(anchor) == h(pred)
        y_pred_decoded_raw[:,:,[-4,-3]] *= y_pred[:,:,[-4,-3]] * y_pred[:,:,[-6,-5]]  
 # (delta_cx(pred) / w(anchor) / cx_variance) * cx_variance * w(anchor) == delta_cx(pred), (delta_cy(pred) / h(anchor) / cy_variance) * cy_variance * h(anchor) == delta_cy(pred)
        y_pred_decoded_raw[:,:,[-4,-3]] += y_pred[:,:,[-8,-7]]  
 # delta_cx(pred) + cx(anchor) == cx(pred), delta_cy(pred) + cy(anchor) == cy(pred)
        y_pred_decoded_raw = convert_coordinates(y_pred_decoded_raw, start_index=-4, conversion='centroids2corners')
```
  
예측한 박스가 노말라이즈되어 있다면 실제 이미지 크기(300*300) 으로 맞춰준다.  
```python
    # 2: If the model predicts normalized box coordinates and they are supposed to be converted back to absolute coordinates, do that

    if normalize_coords:
        y_pred_decoded_raw[:,:,[-4,-2]] *= img_width # Convert xmin, xmax back to absolute coordinates
        y_pred_decoded_raw[:,:,[-3,-1]] *= img_height # Convert ymin, ymax back to absolute coordinates
```  
  
현재  y_pred_decoded_raw `shape = (batch_size, n_boxes, n_classes + 4 coords)`  

```python
   # 3: Apply confidence thresholding and non-maximum suppression per class

    n_classes = y_pred_decoded_raw.shape[-1] - 4 # The number of classes is the length of the last axis minus the four box coordinates

    y_pred_decoded = [] # Store the final predictions in this list
```
  
```python
# 3-1
   for batch_item in y_pred_decoded_raw: # `batch_item` has shape `[n_boxes, n_classes + 4 coords]`
        pred = [] # Store the final predictions for this batch item here
```
  
```python
# 3-2
        for class_id in range(1, n_classes): # For each class except the background class (which has class ID 0)...
            # ...keep only the confidences for that class, making this an array of shape `[n_boxes, 5]` and...              
            single_class = batch_item[:,[class_id, -4, -3, -2, -1]] 
            # ...keep only those boxes with a confidence above the set threshold.            
            threshold_met = single_class[single_class[:,0] > confidence_thresh]
 
            if threshold_met.shape[0] > 0: # If any boxes made the threshold...
                # ...perform NMS on them.                
                maxima = _greedy_nms(threshold_met, iou_threshold=iou_threshold, coords='corners', border_pixels=border_pixels) 
                # Expand the last dimension by one element to have room for the class ID. This is now an arrray of shape `[n_boxes, 6]`                
                maxima_output = np.zeros((maxima.shape[0], maxima.shape[1] + 1)) 
                maxima_output[:,0] = class_id # Write the class ID to the first column...
                maxima_output[:,1:] = maxima # ...and write the maxima to the other columns...
                pred.append(maxima_output) # ...and append the maxima for this class to the list of maxima for this batch item.
```
```python
# 3-3   # Once we're through with all classes, keep only the `top_k` maxima with the highest scores
        if pred: # If there are any predictions left after confidence-thresholding...
            pred = np.concatenate(pred, axis=0)
            if top_k != 'all' and pred.shape[0] > top_k: # If we have more than `top_k` results left at this point, otherwise there is nothing to filter,...
                top_k_indices = np.argpartition(pred[:,1], kth=pred.shape[0]-top_k, axis=0)[pred.shape[0]-top_k:] # ...get the indices of the `top_k` highest-score maxima...
                pred = pred[top_k_indices] # ...and keep only those entries of `pred`...
        else:
            pred = np.array(pred) # Even if empty, `pred` must become a Numpy array.
        y_pred_decoded.append(pred) # ...and now that we're done, append the array of final predictions for this batch item to the output list

    return y_pred_decoded
```