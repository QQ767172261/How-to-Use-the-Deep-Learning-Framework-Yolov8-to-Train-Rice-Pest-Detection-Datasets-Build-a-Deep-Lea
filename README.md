如何使用深度学习框架Yolov8训练水稻虫害检测数据集 通过训练的权重建立深度学习水稻虫害检测系统，智能识别检测卷管螺科，海豚科，蓖麻科，叶螨科，鳞毛蕨科，海葵科等虫害
@[toc]

水稻虫害数据集 yolo 格式，数据集4559张
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1ed5c26eed4d4dcd9dca6f9b61285e9f.png)
数据集概述，
[1]图像标签txt格式
[2]目标检测类别11类（ Curculionidae, Delphacidae, Cicadellidae,Phlaeothripidae,Cecidomyiidae, Hesperiidae,Crambidae, Chloropidae,Ephydridae, Noctuidae,Thripidae。：卷管螺科，海豚科，蓖麻科，叶螨科，鳞毛蕨科，海葵科，克拉姆鱼科，氯磷鱼科，埃菲德龙科，夜蛾科，蝇科）
[3]数据集划分7比2比1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1cdf23c0ee5b40daad951fe6562f1f29.png)


使用YOLOv5训练一个基于水稻虫害数据集的模型，并建立深度学习检测系统，
以下文字及代码仅供参考学习。
### 1. 环境搭建

首先确保安装了必要的库：

```bash
pip install ultralytics opencv-python-headless
```

### 2. 数据准备与预处理

假设同学你的数据集已经标注为YOLO格式，接下来需要对数据集进行组织并划分。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/47b6ccc222c3426a9ae23709236f98fd.png)

#### 创建目录结构

- 在项目根目录下创建`data`文件夹。
- 在`data`文件夹内创建`train`, `val`, `test`三个子文件夹，每个子文件夹下再分别创建`images`和`labels`两个子文件夹。

例如：

```
data/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

将4559张图像按7:2:1的比例分配到上述对应的文件夹中。

### 3. 创建`data.yaml`文件

在项目根目录下创建`data.yaml`文件，内容如下：

```yaml
train: ./data/train/images
val: ./data/val/images
test: ./data/test/images

nc: 11 # 类别数量
names: ['Curculionidae', 'Delphacidae', 'Cicadellidae', 'Phlaeothripidae', 'Cecidomyiidae', 'Hesperiidae', 'Crambidae', 'Chloropidae', 'Ephydridae', 'Noctuidae', 'Thripidae']
```

### 4. 模型训练

开始训练过程，可以使用YOLOv5默认提供的命令行工具：

```bash
python train.py --img 640 --batch 16 --epochs 100 --data data.yaml --cfg yolov5s.yaml --weights yolov5s.pt
```

这里：
- `--img` 设置输入图像尺寸，
- `--batch` 设置批量大小，
- `--epochs` 设置训练周期数，
- `--data` 指定数据配置文件路径，
- `--cfg` 指定模型配置文件路径，
- `--weights` 可选地设置预训练权重文件路径。

### 5. 推理与部署

完成训练后，你可以加载最佳权重文件来进行推理。下面是一个简单的推理脚本示例：

```python
from ultralytics import YOLO
import cv2

model = YOLO('runs/train/exp/weights/best.pt')

def detect_pest(image_path):
    img = cv2.imread(image_path)
    results = model(img)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), int(box.cls.item())]
            label = model.names[class_id]
            print(f"Detected {label} at ({x1}, {y1}) - ({x2}, {y2}), Confidence: {confidence}")
            
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(img, f'{label}: {confidence:.2f}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    
    cv2.imshow('Pest Detection', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

### 6. 性能评估

使用验证集或测试集评估模型性能：

```bash
python val.py --weights runs/train/exp/weights/best.pt --data data.yaml --img 640
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5ece6dc9aec44e8ca31021b443d4f6c2.png)

### 7. 模型导出

训练完成后，如果需要将模型导出为其他格式（如ONNX），可以使用以下命令：

```bash
python export.py --weights runs/train/exp/weights/best.pt --include onnx
```

### 总结

以上是构建基于YOLOv5的水稻虫害检测系统的完整流程，仅供参考，可能你还需要修改路径。
