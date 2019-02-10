각각의 레이어에서 앵커박스를 계산한다. 
컨볼루션을 거친 각각의 레이어는 (feature_map_height, feature_mep_width, n_boxes, 4)의 모양을 가지게 된다. 
        
`self.boxes_list = []` : 각각 레이어에서 앵커 박스를 저장한다.  
`self.wh_list_diag = []` : 각각 예측 레이어에서 박스 너비, 높이  
`self.steps_diag = []` : 각각의 레이어에서 두 박스간 수평, 수직 거리  
`self.offsets_diag = []` : 각각의 예측 레이어에서 Offset
`self.centers_diag = []` : 각각의 예측 레이어에서 앵커 박스 중심 **(cy, cx)** 


 
```python
        ##################################################################################
        # Compute the anchor boxes for each predictor layer.
        ##################################################################################

        # Compute the anchor boxes for each predictor layer. We only have to do this once
        # since the anchor boxes depend only on the model configuration, not on the input data.
        # For each predictor layer (i.e. for each scaling factor) the tensors for that layer's
        # anchor boxes will have the shape `(feature_map_height, feature_map_width, n_boxes, 4)`.

        self.boxes_list = [] # This will store the anchor boxes for each predicotr layer.

        # The following lists just store diagnostic information. Sometimes it's handy to have the
        # boxes' center points, heights, widths, etc. in a list.
        self.wh_list_diag = [] # Box widths and heights for each predictor layer
        self.steps_diag = [] # Horizontal and vertical distances between any two boxes for each predictor layer
        self.offsets_diag = [] # Offsets for each predictor layer
        self.centers_diag = [] # Anchor box center points as `(cy, cx)` for each predictor layer

        # Iterate over all predictor layers and compute the anchor boxes for each one.
        for i in range(len(self.predictor_sizes)):
            boxes, center, wh, step, offset = self.generate_anchor_boxes_for_layer(feature_map_size=self.predictor_sizes[i],
                                                                                   aspect_ratios=self.aspect_ratios[i],
                                                                                   this_scale=self.scales[i],
                                                                                   next_scale=self.scales[i+1],
                                                                                   this_steps=self.steps[i],
                                                                                   this_offsets=self.offsets[i],
                                                                                   diagnostics=True)
            self.boxes_list.append(boxes)
            self.wh_list_diag.append(wh)
            self.steps_diag.append(step)
            self.offsets_diag.append(offset)
            self.centers_diag.append(center)
```

각각의 레이어에서 앵커 박스를 계산한다.
논문에 나와있는데로  
`if (ar==1):` 즉, 종횡비가 1인 경우  
`width = height = size * scale` 이다.  여기서 size는 300 혹은 512이며,  scale은 각 레이어마다 할당된 값이다.
    
`if self.two_boxes_for_ar1:` 의 경우가 특이한데,  
`box_height = box_width = np.sqrt(this_scale * next_scale) * size` 이때는 현재 스케일과 앞의 스케일을 곱해서 루트를 취한 값을 새로운 스케일로 해서 하나 더 추가한다.  
  
참고로 각 레이어의 스케일 값의 경우 저자는  
Pascal VOC은 `scales_pascal = [0.1, 0.2, 0.37, 0.54, 0.71, 0.88, 1.05]`  
msCOCO은 `scales_coco = [0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05]`를 지정해 주었다.  
    
```python
def generate_anchor_boxes_for_layer(self,
                                        feature_map_size,
                                        aspect_ratios,
                                        this_scale,
                                        next_scale,
                                        this_steps=None,
                                        this_offsets=None,
                                        diagnostics=False):

        # Compute box width and height for each aspect ratio.

        # The shorter side of the image will be used to compute `w` and `h` using `scale` and `aspect_ratios`.
        size = min(self.img_height, self.img_width)
        # Compute the box widths and and heights for all aspect ratios
        wh_list = []
        for ar in aspect_ratios:
            if (ar == 1):
                # Compute the regular anchor box for aspect ratio 1.
                box_height = box_width = this_scale * size
                wh_list.append((box_width, box_height))
                if self.two_boxes_for_ar1:
                    # Compute one slightly larger version using the geometric mean of this scale value and the next.
                    box_height = box_width = np.sqrt(this_scale * next_scale) * size
                    wh_list.append((box_width, box_height))
            else:
                box_width = this_scale * size * np.sqrt(ar)
                box_height = this_scale * size / np.sqrt(ar)
                wh_list.append((box_width, box_height))
        wh_list = np.array(wh_list)
        n_boxes = len(wh_list)
```  
  
Step size와 offset을 이용해서 각각 피처맵 셀의 박스 중심점을 찾아낸다. 즉, 그리드를 만들어 낸다.  

step sizes : 앵커 박스 중심점이 얼마나 떨어져 있는지 계산한다.   
```python
        # Compute the step sizes, i.e. how far apart the anchor box center points will be vertically and horizontally.
        if (this_steps is None):
            step_height = self.img_height / feature_map_size[0]
            step_width = self.img_width / feature_map_size[1]
        else:
            if isinstance(this_steps, (list, tuple)) and (len(this_steps) == 2):
                step_height = this_steps[0]
                step_width = this_steps[1]
            elif isinstance(this_steps, (int, float)):
                step_height = this_steps
                step_width = this_steps
```  
  
offset: 어떠한 픽셀 값을 첫번째 앵커 박스 중심점이 가질 것인지 결정한다.  
```python
        # Compute the offsets, i.e. at what pixel values the first anchor box center point will be from the top and from the left of the image.
        if (this_offsets is None):
            offset_height = 0.5
            offset_width = 0.5
        else:
            if isinstance(this_offsets, (list, tuple)) and (len(this_offsets) == 2):
                offset_height = this_offsets[0]
                offset_width = this_offsets[1]
            elif isinstance(this_offsets, (int, float)):
                offset_height = this_offsets
                offset_width = this_offsets
```  
  
offset과 step_size를 계산했으니, 앵커박스 중심점을 가진 그리드셀을 계산할 수 있다. 
![ssd_gridcell](https://www.dropbox.com/preview/research/dont_delete/ssd_gridcell.png)  

```python
        # Now that we have the offsets and step sizes, compute the grid of anchor box center points.
        cy = np.linspace(offset_height * step_height, (offset_height + feature_map_size[0] - 1) * step_height, feature_map_size[0])
        cx = np.linspace(offset_width * step_width, (offset_width + feature_map_size[1] - 1) * step_width, feature_map_size[1])
        cx_grid, cy_grid = np.meshgrid(cx, cy)
        cx_grid = np.expand_dims(cx_grid, -1) # This is necessary for np.tile() to do what we want further down
        cy_grid = np.expand_dims(cy_grid, -1) # This is necessary for np.tile() to do what we want further down
```  
  
하지만, 위의 코드는 가독성이 떨어진다. 다음과 같이 간단하게 표현할 수 있다.  
위의 코드는 offset과 step_size, feature_map_size로 부터 인터폴레이션으로 그리드를 구했지만,  
아래 코드는 feature_map_size로 부터 **그리드 좌표**를 구하고, 각각의 좌표에 offset을 더하고 layer_step을 곱해 그리드를 구한다.  
`layer_steps = [8, 16, 32, 64, 100, 300]`
```python
    def get_layer_anchors(self, layer_shape, anchor_scale, extra_anchor_scale, anchor_ratio, layer_step, offset = 0.5):
        ''' assume layer_shape[0] = 6, layer_shape[1] = 5
        x_on_layer = [[0, 1, 2, 3, 4],
                       [0, 1, 2, 3, 4],
                       [0, 1, 2, 3, 4],
                       [0, 1, 2, 3, 4],
                       [0, 1, 2, 3, 4],
                       [0, 1, 2, 3, 4]]
        y_on_layer = [[0, 0, 0, 0, 0],
                       [1, 1, 1, 1, 1],
                       [2, 2, 2, 2, 2],
                       [3, 3, 3, 3, 3],
                       [4, 4, 4, 4, 4],
                       [5, 5, 5, 5, 5]]
        '''
        with tf.name_scope('get_layer_anchors'):
            x_on_layer, y_on_layer = tf.meshgrid(tf.range(layer_shape[1]), tf.range(layer_shape[0]))

            y_on_image = (tf.cast(y_on_layer, tf.float32) + offset) * layer_step / self._img_shape[0]
            x_on_image = (tf.cast(x_on_layer, tf.float32) + offset) * layer_step / self._img_shape[1]
```
