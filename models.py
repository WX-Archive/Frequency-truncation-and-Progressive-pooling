import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from tqdm import tqdm
from sklearn.metrics import f1_score  # 引入 F1 计算工具
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
import time
class ArrayDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels = None):
        # images: (N, H, W, C) 或 (N, C, H, W)
        # labels: (N,)
        self.images = images
        self.labels = labels  # 标签必须是整数
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx] if self.labels is not None else None
        return image, label

def collate_with_none(batch):
    """处理 label 为 None 的情况"""
    v = [0 for i in range(6)]
    list(range(1200))
    images = torch.stack([item[0] for item in batch], dim=0)
    
    labels = [item[1] for item in batch]
    if all(l is not None for l in labels):
        labels = torch.stack(labels, dim=0)
    else:
        labels = None
    return images, labels

# ==================== 7. 可视化工具 ====================
def visualize_samples(samples, s1, s2, title = 'Generated Samples', save_path = None):
    """可视化生成的样本"""
    #samples = (samples + 1) / 2  # [-1,1] -> [0,1]
    samples = samples.cpu().numpy()
    
    B = samples.shape[0]
    grid_size = int(math.sqrt(B))
    
    #fig, axes = plt.subplots(grid_size, grid_size, figsize = (8, 8))
    #print(int(samples.shape[3]))
    #print(int(samples.shape[2]))
    if s1 * s2 > 1:
        fig, axes = plt.subplots(s1, s2, figsize = (int(samples.shape[3] / 8 * s2), int(samples.shape[2]) / 8 * s1))
        fig.suptitle(title)
        for i, ax in enumerate(axes.flat):
            if i < s1 * s2:
                img = np.transpose(samples[i], (1, 2, 0))
                img = np.clip(img, 0, 1)
                ax.imshow(img, cmap = 'Greys_r')
                ax.tick_params(axis = 'x', labelsize = 30)  # x轴
                ax.tick_params(axis = 'y', labelsize = 30)  # y轴
                #ax.axis('off')
                plt.tight_layout()
    if s1 * s2 == 1:
        img = np.transpose(samples[0], (1, 2, 0))
        img = np.clip(img, 0, 1)
        plt.imshow(img, cmap = 'Greys_r') # 显示图片
        plt.show()

    if save_path:
        plt.savefig(save_path)
    plt.show()

def visualize_list(samples, s1, s2, title = 'Generated Samples', save_path = None):
    """可视化生成的样本"""
    #samples = (samples + 1) / 2  # [-1,1] -> [0,1]
    
    #samples = samples.cpu().numpy()
    
    B = len(samples)
    y = list(range(B))
    for i in range(B):
        y[i] = samples[i].cpu().numpy()
    grid_size = int(math.sqrt(B))
    
    #fig, axes = plt.subplots(grid_size, grid_size, figsize = (8, 8))
    #print(int(samples.shape[3]))
    #print(int(samples.shape[2]))

    fig, axes = plt.subplots(s1, s2, figsize = (int(y[0].shape[2] / 8 * s2), int(y[0].shape[1]) / 8 * s1))

    fig.suptitle(title)
    
    for i, ax in enumerate(axes.flat):
        if i < s1 * s2:
            print(y[i].shape)
            img = np.transpose(y[i], (1, 2, 0))
            img = np.clip(img, 0, 1)
            ax.imshow(img)
            ax.tick_params(axis = 'x', labelsize = 30)  # x轴
            ax.tick_params(axis = 'y', labelsize = 30)  # y轴
        #ax.axis('off')
        
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
    
def norm_RGB(x):
    mean_all = torch.mean(x, dim = [0, 2, 3], keepdim = True) 
    std_all = torch.std(x, dim = [0, 2, 3], keepdim = True)
    y = (x - mean_all) / std_all
    return y

# ==================== 8. 训练流程 ====================
def training(
    model, 
    train_dataloader,
    test_dataloader,
    optimizer,
    criterion,
    epochs = 50,
    device = 'cuda',
    save_every = 10,
    losses = [],
    Acc_train = [],
    Acc_test = [],
    F1_train = [],
    F1_test = [],
    start_p = 0,
):
    model.train()
    model.to(device)
    
    #losses = []
    
    for epoch in range(start_p, epochs + start_p):
        start = time.perf_counter() # 开始计时
        
        # 初次保存-2026.12.10
        avg_loss = 0
        if epoch == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f'checkpoint_epoch{epoch + 0}.pt')
        
        loss_sum, correct, total = 0.0, 0, 0
        train_preds_list = []
        train_labels_list = []
        pbar = tqdm(train_dataloader, desc = f'Epoch {epoch + 1}/{epochs + start_p}')
        # 训练集
        for batch_idx, (x_0, L_0) in enumerate(pbar):
            x, y = x_0.to(device), L_0.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y.argmax(1)).sum().item()
            total += x.size(0)
            # 收集标签和预测（必须转回 CPU 并变成 numpy 格式）
            train_preds_list.extend(out.argmax(1).cpu().numpy())
            train_labels_list.extend(y.argmax(1).cpu().numpy())
        avg_loss = loss_sum / total
        acc_train = correct / total
        f1_train_epoch = f1_score(train_labels_list, train_preds_list, average = 'weighted', zero_division = 0)

        Acc_train.append(acc_train)
        losses.append(avg_loss)
        F1_train.append(f1_train_epoch)
        
        print(f'\nEpoch {epoch + 1} | Avg Loss: {avg_loss:.4f}')
        print(f'\nEpoch {epoch + 1} | Accuracy(train): {acc_train:.4f}')
        print(f'\nEpoch {epoch + 1} | F1_train(train): {f1_train_epoch:.4f}')

        # 测试集
        model.eval()  # 关闭 Dropout，固定 Norm 统计量
        loss_sum, correct, total = 0.0, 0, 0
        test_preds_list = []
        test_labels_list = []
        with torch.no_grad():  # 关闭梯度计算，节省显存
            for x, y in test_dataloader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                correct += (out.argmax(1) == y.argmax(1)).sum().item()
                total += x.size(0)
                # 收集标签和预测（必须转回 CPU 并变成 numpy 格式）
                test_preds_list.extend(out.argmax(1).cpu().numpy())
                test_labels_list.extend(y.argmax(1).cpu().numpy())
            f1_test_epoch = f1_score(test_labels_list, test_preds_list, average = 'weighted', zero_division = 0)    
            acc_test = correct / total
            Acc_test.append(acc_test)
            F1_test.append(f1_test_epoch)    
                
        print(f'\nEpoch {epoch + 1} | Accuracy(test): {acc_test:.4f}')
        print(f'\nEpoch {epoch + 1} | F1_test(test): {f1_test_epoch:.4f}')
        # 定期保存
        if (epoch + 1) % save_every == 0 or epoch == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f'checkpoint_epoch{epoch + 1}.pt')
        end = time.perf_counter() # 开始计时
        time_spant = end - start
        print(f'用时: {time_spant:.2f} s')
    return losses, Acc_train, Acc_test, F1_train, F1_test

class FrequencySeparation2(nn.Module):
    """频域高低频分离模块 - 修复版"""
    def __init__(self, side, D0 = 30):
        super().__init__()
        self.f = -1
        self.i = 0
        self.type = 'FrequencySeparation'
        # 创建动态mask（适应不同尺寸）
        cy, cx = side // 2, side // 2
        u = np.arange(side) - cy
        v = np.arange(side) - cx
        V, U = np.meshgrid(v, u)          # 注意 meshgrid 顺序
        D = np.sqrt(U**2 + V**2)
        H0 = torch.tensor(np.exp(-(D**2) / (2 * D0**2))).float()
        self.register_buffer('H0', H0)        

    def F_add(self, x_fft, H):
        low_fft = x_fft * H
        high_fft = x_fft * (1 - H)

        # IFFT
        low = torch.fft.ifftshift(low_fft, dim = (-2, -1))
        low = torch.fft.ifft2(low, dim = (-2, -1))
        #low = 1 - (low.real**2 + low.imag**2)**0.5
        #low = 1 - low.real
        
        high = torch.fft.ifftshift(high_fft, dim = (-2, -1))
        high = torch.fft.ifft2(high, dim = (-2, -1))
        #high = (high.real**2 + high.imag**2)**0.5
        #high = high.real
        return high.real, low.real

    def forward(self, x):
        # ============ 新增：灰度转化模块 ============
        # x 的形状可能是 [B, 3, 256, 256] 或者 [B, 1, 256, 256]
        if x.size(1) == 3:
            # 使用标准的 ITU-R BT.601 灰度转换公式
            # Y = 0.299*R + 0.587*G + 0.114*B
            x_gray = 0.299 * x[:, 0:1, :, :] + 0.587 * x[:, 1:2, :, :] + 0.114 * x[:, 2:3, :, :]
        else:
            x_gray = x  # 如果本身就是单通道，直接使用
        # FFT
        x_fft = torch.fft.fft2(x_gray, dim = (-2, -1))
        x_fft = torch.fft.fftshift(x_fft, dim = (-2, -1))
        
        # 分离
        high0, low0 = self.F_add(x_fft, self.H0)
        y0 = torch.cat([high0, low0], dim = 1)
        return y0

class FrequencySeparation3(nn.Module):
    def __init__(self, D0 = 30):
        super().__init__()
        self.D0 = D0
        self.i = 0
        self.f = -1
        self.type = 'FrequencySeparation'
        self.out_channels = 2          # 供 parse_model 识别输出通道        
        self._H0 = None
        self._mask_key = None

    def _get_mask(self, H, W, device, dtype):
        key = (H, W, device, dtype)
        if self._mask_key != key:
            cy, cx = H // 2, W // 2
            u = torch.arange(H, device=device, dtype=dtype) - cy
            v = torch.arange(W, device=device, dtype=dtype) - cx
            D = torch.sqrt(u[:, None] ** 2 + v[None, :] ** 2)
            self._H0 = torch.exp(-(D ** 2) / (2 * self.D0 ** 2))
            self._mask_key = key
        return self._H0

    def F_add(self, x_fft, H):
        low_fft = x_fft * H
        high_fft = x_fft * (1 - H)

        low = torch.fft.ifftshift(low_fft, dim=(-2, -1))
        low = torch.fft.ifft2(low, dim=(-2, -1))

        high = torch.fft.ifftshift(high_fft, dim=(-2, -1))
        high = torch.fft.ifft2(high, dim=(-2, -1))
        return high.real, low.real

    def forward(self, x):
        if x.size(1) == 3:
            x_gray = 0.299 * x[:, 0:1, :, :] + 0.587 * x[:, 1:2, :, :] + 0.114 * x[:, 2:3, :, :]
        else:
            x_gray = x

        H, W = x_gray.shape[-2:]
        H0 = self._get_mask(H, W, x_gray.device, x_gray.dtype)

        x_fft = torch.fft.fft2(x_gray, dim=(-2, -1), norm='ortho')
        x_fft = torch.fft.fftshift(x_fft, dim=(-2, -1))

        high0, low0 = self.F_add(x_fft, H0)
        return torch.cat([high0, low0], dim=1)
    
class Taylor(nn.Module):
    """
    自定义激活函数: y = a * x^2 + b * x
    - 4D 卷积层: a 和 b 的形状为 (1, C, 1, 1)
    - 2D 全连接层: a 和 b 的形状为 (1, C)
    """
    def __init__(self, dim, channels):
        super().__init__()
        self.dim = dim
        
        if dim == 4:
            # a 初始化为 0，b 初始化为 1，使得初始状态 y = x
            self.a = nn.Parameter(torch.ones(1, channels, 1, 1) / 100)
            self.b = nn.Parameter(torch.zeros(1, channels, 1, 1) / 100)
            self.c = nn.Parameter(torch.zeros(1, channels, 1, 1) / 100)
            self.d = nn.Parameter(torch.zeros(1, channels, 1, 1) / 100)
            self.e = nn.Parameter(torch.zeros(1, channels, 1, 1) / 100)
            self.f = nn.Parameter(torch.zeros(1, channels, 1, 1) / 100)
            self.g = nn.Parameter(torch.zeros(1, channels, 1, 1) / 100)
            self.h = nn.Parameter(torch.zeros(1, channels, 1, 1) / 100)

        elif dim == 2:
            self.a = nn.Parameter(torch.ones(1, channels) / 100)
            self.b = nn.Parameter(torch.zeros(1, channels) / 100)
            self.c = nn.Parameter(torch.zeros(1, channels) / 100)
            self.d = nn.Parameter(torch.zeros(1, channels) / 100)
            self.e = nn.Parameter(torch.zeros(1, channels) / 100)
            self.f = nn.Parameter(torch.zeros(1, channels) / 100)
            self.g = nn.Parameter(torch.zeros(1, channels) / 100)
            self.h = nn.Parameter(torch.zeros(1, channels) / 100)

        else:
            raise ValueError(f'Quadratic 只支持 2D/4D，收到 {dim}D')

    def forward(self, x):
        # 按照公式 y = a * x^2 + b * x 计算
        y = self.a * x + self.b * (x ** 2)
        #y = self.a * x + self.b * (x ** 2) + self.c * (x ** 3)
        #y = self.a * x + self.b * (x ** 2) + self.c * (x ** 3) + self.d * (x ** 4)
        #y = self.a * x + self.b * (x ** 2) + self.c * (x ** 3) + self.d * (x ** 4) + self.e * (x ** 5)
        #y = self.a * x + self.b * (x ** 2) + self.c * (x ** 3) + self.d * (x ** 4) + self.e * (x ** 5) + self.f * (x ** 6)
        #y = self.a * x + self.b * (x ** 2) + self.c * (x ** 3) + self.d * (x ** 4) + self.e * (x ** 5) + self.f * (x ** 6) + self.g * (x ** 7) + self.h * (x ** 8)
        return y * 100
    
def get_activation(act, dim = None, channels = None):
    """
    统一管理激活函数的生成。
    支持传入: 字符串 ('relu', 'gelu', 'taylor'等)、类名 (nn.ReLU)、或实例 (nn.ReLU())。
    """
    # 1. 如果传入的是字符串
    if isinstance(act, str):
        act = act.lower()
        if act == 'relu':       return nn.ReLU()
        elif act == 'leaky_relu':return nn.LeakyReLU(0.01)
        elif act == 'prelu':    return nn.PReLU(num_parameters = channels, init = 0.25)
        elif act == 'gelu':     return nn.GELU()
        elif act == 'mish':     return nn.Mish(inplace = True)
        elif act == 'silu':     return nn.SiLU()
        elif act == 'sigmoid':  return nn.Sigmoid()
        elif act == 'taylor':   return Taylor(dim = dim, channels = channels)
        elif act == 'mixed':    return Mixed(dim = dim, channels = channels)
        elif act == 'mixed2':   return Mixed2(dim = dim, channels = channels)
        elif act == 'swish_b':  return LearnableSwish(channels = channels, dim = dim, init_beta = 1.0, per_channel = False)
        elif act == 'rational': return RationalActivation(degree = 2, use_softplus = True)

        else: raise ValueError(f'不支持的激活函数字符串: {act}')
            
    # 2. 如果传入的是类 (如 act=nn.ReLU)
    elif isinstance(act, type) and issubclass(act, nn.Module):
        if act == Taylor:
            return Taylor(dim = dim, channels = channels)
        return act()
        
    # 3. 如果传入的是实例 (如 act=nn.ReLU())
    elif isinstance(act, nn.Module):
        if isinstance(act, Taylor):
            raise ValueError("使用 Taylor 时，请传入字符串 'taylor' 或 Taylor 类，以便自动配置参数")
        return act
        
    else:
        raise TypeError(f'无法识别的激活函数类型: {type(act)}')
        
class BasicConv2d(nn.Module):
    """Conv2d + BatchNorm + ReLU，GoogLeNet 中所有卷积层的标准封装。"""
    def __init__(self, in_channels, out_channels, dim = 4, act = 'relu', **kwargs):
        super().__init__()
        
        def act_layer(dim, channels):
            return get_activation(act, dim = dim, channels = channels)
        
        self.conv = nn.Conv2d(in_channels, out_channels, bias = False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps = 0.001)
        self.af = act_layer(dim = dim, channels = out_channels)
        
    def forward(self, x):
        x = self.bn(self.conv(x))
        y = self.af(x)
        return y


class Inception(nn.Module):
    """标准 Inception 模块：四条并行分支，输出在通道维拼接。"""
    def __init__(self, in_channels, ch1x1, ch3x3red, ch3x3,
                 ch5x5red, ch5x5, pool_proj, act = 'relu'):
        super().__init__()
        self.branch1 = BasicConv2d(in_channels, ch1x1, kernel_size = 1, act = act)
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, ch3x3red, kernel_size = 1, act = act),
            BasicConv2d(ch3x3red, ch3x3, kernel_size = 3, padding = 1, act = act)
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, ch5x5red, kernel_size = 1, act = act),
            BasicConv2d(ch5x5red, ch5x5, kernel_size = 5, padding = 2, act = act)
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size = 3, stride = 1, padding = 1),
            BasicConv2d(in_channels, pool_proj, kernel_size = 1, act = act)
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        return torch.cat([b1, b2, b3, b4], dim = 1)


class InceptionAux(nn.Module):
    """辅助分类器，挂在 inception4a 和 inception4d 之后，仅在训练时启用。"""
    def __init__(self, in_channels, num_classes, input_size, act = 'relu'):
        super().__init__()
        # 根据输入尺寸选择池化方式：ImageNet 用 5x5/stride3，CIFAR 用自适应或小核
        if input_size >= 224:
            self.pool = nn.AvgPool2d(kernel_size = 5, stride = 3)
        else:
            self.pool = nn.AdaptiveAvgPool2d((4, 4))

        self.conv = BasicConv2d(in_channels, 128, kernel_size = 1, act = act)
        self.fc1 = nn.Linear(128 * 4 * 4, 1024)
        self.fc2 = nn.Linear(1024, num_classes)
        self.dropout = nn.Dropout(0.7)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x), inplace=True)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# 2026.12.24
class GoogLeNet(nn.Module):
    def __init__(self, num_classes = 1000, aux_logits = False,
                 input_size = 256, stem_type = 'auto'):
        super().__init__()
        self.aux_logits = aux_logits
        self.input_size = input_size

        # ---------- Stem ----------
        # ImageNet: 7x7 s2 -> pool3x3 s2 -> 1x1 -> 3x3 -> pool3x3 s2
        # CIFAR:    3x3 s1 -> pool2x2 s2 -> 1x1 -> 3x3 -> pool2x2 s2
        if stem_type == "auto":
            stem_type = "imagenet" if input_size >= 224 else "cifar"

        if stem_type == 'imagenet':
            self.stem = nn.Sequential(
                BasicConv2d(3, 64, kernel_size = 7, stride = 2, padding = 3),
                nn.MaxPool2d(3, stride = 2, padding = 1),
                BasicConv2d(64, 64, kernel_size = 1),
                BasicConv2d(64, 192, kernel_size = 3, padding = 1),
                nn.MaxPool2d(3, stride = 2, padding = 1),
            )
        else:  # cifar
            self.stem = nn.Sequential(
                BasicConv2d(3, 64, kernel_size = 3, stride = 1, padding = 1),
                nn.MaxPool2d(2, stride = 2),
                BasicConv2d(64, 64, kernel_size = 1),
                BasicConv2d(64, 192, kernel_size = 3, padding = 1),
                nn.MaxPool2d(2, stride = 2),
            )

        # ---------- Inception 阶段 ----------
        # 3a, 3b
        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(3, stride = 2, padding = 1)

        # 4a – 4e
        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(3, stride = 2, padding = 1)

        # 5a, 5b
        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)

        # ---------- 辅助分类器 ----------
        if self.aux_logits:
            # 注意：inception4a 输出通道为 512，4d 输出通道为 528
            self.aux1 = InceptionAux(512, num_classes, input_size)
            self.aux2 = InceptionAux(528, num_classes, input_size)

        # ---------- 分类头 ----------
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        # Stem
        x = self.stem(x)

        # Stage 3
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)

        # Stage 4
        x = self.inception4a(x)
        aux1 = self.aux1(x) if (self.training and self.aux_logits) else None

        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        aux2 = self.aux2(x) if (self.training and self.aux_logits) else None

        x = self.inception4e(x)
        x = self.maxpool4(x)

        # Stage 5
        x = self.inception5a(x)
        x = self.inception5b(x)

        # Head
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        out = self.fc(x)

        if self.training and self.aux_logits:
            return out, aux1, aux2
        return out
    
class GoogLeNet_modified(nn.Module):
    def __init__(self, in_channels = 3, num_classes = 1000, aux_logits = False, poolsize = [2, 2, 2, 2],
                 input_size = 256, stem_type = 'auto', act = 'relu', T = 2):
        super().__init__()
        self.aux_logits = aux_logits
        self.input_size = input_size
        
        # ---------- Stem ----------
        # ImageNet: 7x7 s2 -> pool3x3 s2 -> 1x1 -> 3x3 -> pool3x3 s2
        # CIFAR:    3x3 s1 -> pool2x2 s2 -> 1x1 -> 3x3 -> pool2x2 s2
        self.freq_sep = FrequencySeparation2(side = 256, D0 = T)
        
        if stem_type == 'auto':
            stem_type = 'imagenet' if input_size >= 224 else 'cifar'

        if stem_type == 'imagenet':
            self.stem = nn.Sequential(
                BasicConv2d(in_channels, 64, kernel_size = 7, stride = 2, padding = 3, act = act),
                nn.MaxPool2d(kernel_size = poolsize[0], stride = 2, padding = int((poolsize[0] - 1) / 2)),
                BasicConv2d(64, 64, kernel_size = 1, act = act),
                BasicConv2d(64, 192, kernel_size = 3, padding = 1, act = act),
                nn.MaxPool2d(kernel_size = poolsize[1], stride = 2, padding = int((poolsize[1] - 1) / 2)),
            )
        else:  # cifar
            self.stem = nn.Sequential(
                BasicConv2d(in_channels, 64, kernel_size = 3, stride = 1, padding = 1, act = act),
                nn.MaxPool2d(kernel_size = poolsize[0], stride = 2, padding = int((poolsize[0] - 1) / 2)),
                BasicConv2d(64, 64, kernel_size = 1, act = act),
                BasicConv2d(64, 192, kernel_size = 3, padding = 1, act = act),
                nn.MaxPool2d(kernel_size = poolsize[1], stride = 2, padding = int((poolsize[1] - 1) / 2)),
            )

        # ---------- Inception 阶段 ----------
        # 3a, 3b
        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32, act = act)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64, act = act)
        self.maxpool3 = nn.MaxPool2d(kernel_size = poolsize[2], stride = 2, padding = int((poolsize[2] - 1) / 2))

        # 4a – 4e
        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64, act = act)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64, act = act)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64, act = act)
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64, act = act)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128, act = act)
        self.maxpool4 = nn.MaxPool2d(kernel_size = poolsize[3], stride = 2, padding = int((poolsize[3] - 1) / 2))

        # 5a, 5b
        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128, act = act)
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128, act = act)

        # ---------- 辅助分类器 ----------
        if self.aux_logits:
            # 注意：inception4a 输出通道为 512，4d 输出通道为 528
            self.aux1 = InceptionAux(512, num_classes, input_size)
            self.aux2 = InceptionAux(528, num_classes, input_size)

        # ---------- 分类头 ----------
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.freq_sep(x)
        #print(x.shape)
        # Stem
        x = self.stem(x)

        # Stage 3
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)

        # Stage 4
        x = self.inception4a(x)
        aux1 = self.aux1(x) if (self.training and self.aux_logits) else None

        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        aux2 = self.aux2(x) if (self.training and self.aux_logits) else None

        x = self.inception4e(x)
        x = self.maxpool4(x)

        # Stage 5
        x = self.inception5a(x)
        x = self.inception5b(x)

        # Head
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        out = self.fc(x)

        if self.training and self.aux_logits:
            return out, aux1, aux2
        return out

class ResBlock(nn.Module):
    """ResNet-18 使用的基础残差块：两层 3x3 卷积 + 恒等/投影捷径。"""
    expansion = 1

    def __init__(self, in_planes, planes, stride = 1, downsample = None):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size = 3, stride = stride,
            padding = 1, bias = False
        )
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size = 3, stride = 1,
            padding = 1, bias = False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = F.relu(self.bn1(self.conv1(x)), inplace = True)
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = F.relu(out, inplace = True)
        return out
    
class ResBlock_m(nn.Module):
    """ResNet-18 使用的基础残差块：两层 3x3 卷积 + 恒等/投影捷径。"""
    expansion = 1

    def __init__(self, in_planes, planes, stride = 1, s = 1, dim = 4, act = 'relu', downsample = None):
        super().__init__()
        def act_layer(dim, channels):
            return get_activation(act, dim = dim, channels = channels)
        self.af = act_layer(dim = dim, channels = planes)
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size = 3, stride = 1,
            padding = 1, bias = False
        )
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size = 3, stride = 1,
            padding = 1, bias = False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample
        self.stride = stride
        self.maxpool = nn.MaxPool2d(kernel_size = s, stride = stride, padding = int((s - 1) / 2))

    def forward(self, x):
        identity = x

        out = self.bn1(self.conv1(x))
        out = self.af(out)
        out = self.maxpool(out)
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(identity)  # 关键修复：用 identity，不用被覆盖的 x

        out = out + identity
        out = self.af(out)
        return out

class ResNet18(nn.Module):
    def __init__(self, num_classes = 1000, input_size = 256,
                 stem_type = 'auto', zero_init_residual = False):
        super().__init__()

        # ---------- Stem ----------
        # ImageNet: 7x7 s2 + maxpool s2
        # CIFAR:    3x3 s1 + 无 maxpool
        if stem_type == 'auto':
            stem_type = "imagenet" if input_size >= 224 else "cifar"

        if stem_type == "imagenet":
            self.in_planes = 64
            self.conv1 = nn.Conv2d(
                3, 64, kernel_size = 7, stride = 2, padding = 3, bias = False
            )
            self.bn1 = nn.BatchNorm2d(64)
            self.maxpool = nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)
        else:  # cifar
            self.in_planes = 64
            self.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm2d(64)
            self.maxpool = nn.Identity()

        # ---------- Residual Stages ----------
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        # ---------- Head ----------
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * ResBlock.expansion, num_classes)

        # ---------- 从头训练初始化 ----------
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, ResBlock):
                    nn.init.zeros_(m.bn2.weight)

    def _make_layer(self, planes, num_blocks, stride):
        downsample = None
        if stride != 1 or self.in_planes != planes * ResBlock.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_planes, planes * ResBlock.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes * ResBlock.expansion),
            )

        layers = []
        layers.append(
            ResBlock(self.in_planes, planes, stride, downsample)
        )
        self.in_planes = planes * ResBlock.expansion

        for _ in range(1, num_blocks):
            layers.append(
                ResBlock(self.in_planes, planes, stride=1)
            )

        return nn.Sequential(*layers)

    def forward(self, x): 
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace = True)
        #x = F.relu(x)

        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
    
class ResNet18_modified(nn.Module):
    def __init__(self, in_channels = 3, num_classes = 1000, input_size = 256, poolsize = [2, 2, 2, 2], 
                 stem_type = 'auto', zero_init_residual = False, dim = 4, act = 'relu', T = 2):
        super().__init__()
        def act_layer(dim, channels):
            return get_activation(act, dim = dim, channels = channels)
        self.af = act_layer(dim = dim, channels = 64)
        self.freq_sep = FrequencySeparation2(side = 256, D0 = T)
        # ---------- Stem ----------
        # ImageNet: 7x7 s2 + maxpool s2
        # CIFAR:    3x3 s1 + 无 maxpool
        if stem_type == 'auto':
            stem_type = 'imagenet' if input_size >= 224 else 'cifar'

        if stem_type == 'imagenet':
            self.in_planes = 64
            self.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size = 7, stride = 2, padding = 3, bias = False
            )
            self.bn1 = nn.BatchNorm2d(64)
            self.maxpool = nn.MaxPool2d(kernel_size = poolsize[0], stride = 2, padding = int((poolsize[0] - 1) / 2))
        else:  # cifar
            self.in_planes = 64
            self.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size = 3, stride = 1, padding = 1, bias = False
            )
            self.bn1 = nn.BatchNorm2d(64)
            self.maxpool = nn.Identity()

        # ---------- Residual Stages ----------
        self.layer1 = self._make_layer(64, 2, stride = 1, s = 1, act = act)
        self.layer2 = self._make_layer(128, 2, stride = 2, s = poolsize[1], act = act)
        self.layer3 = self._make_layer(256, 2, stride = 2, s = poolsize[2], act = act)
        self.layer4 = self._make_layer(512, 2, stride = 2, s = poolsize[3], act = act)

        # ---------- Head ----------
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * ResBlock_m.expansion, num_classes)

        # ---------- 从头训练初始化 ----------
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, ResBlock_m):
                    nn.init.zeros_(m.bn2.weight)

    def _make_layer(self, planes, num_blocks, stride, s, act = 'relu'):
        downsample = None
        if stride != 1 or self.in_planes != planes * ResBlock_m.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_planes, planes * ResBlock_m.expansion,
                    kernel_size = 1, stride = stride, bias = False
                ),
                nn.BatchNorm2d(planes * ResBlock_m.expansion),
            )
        layers = []
        layers.append(
            ResBlock_m(self.in_planes, planes, stride = stride, s = s, act = act, downsample = downsample)
        )
        self.in_planes = planes * ResBlock_m.expansion

        for _ in range(1, num_blocks):
            layers.append(
                ResBlock_m(self.in_planes, planes, stride = 1, s = 1, act = act)
            )

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.freq_sep(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.af(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
    
###### MobileNetV2 #########
class ConvBNReLU(nn.Sequential):
    """Conv2d + BN + ReLU6，MobileNetV2 的标准卷积单元。"""

    def __init__(self, in_planes, out_planes, kernel_size = 3,
                 stride = 1, groups = 1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride,
                      padding, groups = groups, bias = False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU6(inplace=True),
        )

class InvertedResidual(nn.Module):
    """MobileNetV2 核心块：1x1 扩展 -> 3x3 depthwise -> 1x1 linear 投影。"""

    def __init__(self, inp, oup, stride=1, expand_ratio=6):
        super().__init__()
        assert stride in [1, 2]
        self.stride = stride
        hidden_dim = int(round(inp * expand_ratio))
        # 仅当 stride=1 且输入输出通道一致时才加残差
        self.use_res_connect = (self.stride == 1 and inp == oup)

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))
        layers.extend([
            # depthwise 3x3
            ConvBNReLU(hidden_dim, hidden_dim, kernel_size=3,
                       stride=stride, groups=hidden_dim),
            # pointwise-linear：投影回输出通道，不加激活
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        if self.use_res_connect:
            return x + out
        return out

class MobileNetV2(nn.Module):
    def __init__(self, num_classes=1000, input_size=224,
                 width_mult=1.0, stem_type="auto",
                 last_channel=None, dropout=0.2):
        super().__init__()

        if stem_type == "auto":
            stem_type = "imagenet" if input_size >= 224 else "cifar"

        # 标准 ImageNet stem stride=2；CIFAR 32x32 用 stride=1
        stem_stride = 2 if stem_type == "imagenet" else 1

        # [t(扩展系数), c(输出通道), n(重复次数), s(步长)]
        cfg = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        # ---------- Stem ----------
        input_channel = int(round(32 * width_mult))
        features = [
            ConvBNReLU(3, input_channel, kernel_size=3, stride=stem_stride)
        ]

        # ---------- 7 个倒残差阶段 ----------
        for t, c, n, s in cfg:
            output_channel = int(round(c * width_mult))
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(
                    InvertedResidual(input_channel, output_channel,
                                     stride=stride, expand_ratio=t)
                )
                input_channel = output_channel

        # ---------- 最后 1x1 卷积 ----------
        if last_channel is None:
            last_channel = 1280 if stem_type == "imagenet" else 512
        last_channel = int(round(last_channel * max(1.0, width_mult)))
        features.append(
            ConvBNReLU(input_channel, last_channel, kernel_size=1)
        )
        self.features = nn.Sequential(*features)

        # ---------- 分类头 ----------
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(last_channel, num_classes)

        # ---------- 从头训练初始化 ----------
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

import torch
import torch.nn as nn


class ConvBNReLU_m(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride = 1, groups = 1, act = 'relu'):
        padding = (kernel_size - 1) // 2
        def act_layer(dim, channels):
            return get_activation(act, dim = dim, channels = channels)
        super().__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride,
                      padding, groups = groups, bias = False),
            nn.BatchNorm2d(out_planes),
            #nn.ReLU6(inplace=True),
            act_layer(dim = 4, channels = out_planes), 
        )

class InvertedResidual_m(nn.Module):
    """倒残差块：下采样改为 MaxPool(pool_kernel, stride=2)。"""

    def __init__(self, inp, oup, stride = 1, expand_ratio = 6, pool_kernel = 3, act = 'relu'):
        super().__init__()
        assert stride in [1, 2]
        self.stride = stride
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = (self.stride == 1 and inp == oup)

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU_m(inp, hidden_dim, kernel_size = 1, act = act))

        # depthwise 3x3，stride 固定 1
        layers.append(ConvBNReLU_m(hidden_dim, hidden_dim,
                                 kernel_size = 3, stride = 1,
                                 groups = hidden_dim, act = act))

        # 下采样
        if stride == 2:
            layers.append(nn.MaxPool2d(pool_kernel, stride = 2,
                                       padding = (pool_kernel - 1) // 2))

        # 线性投影
        layers.extend([
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        return x + out if self.use_res_connect else out

class MobileNetV2_modified(nn.Module):
    def __init__(self, in_channels = 3, num_classes = 1000, input_size = 256, width_mult = 1.0,
                 stem_type = 'auto', last_channel = None, dropout = 0.2,
                 pool_kernels = [2, 2, 2, 2, 2], act = 'relu', T = 2):
        """
        pool_kernels: 列表，按顺序对应每个下采样位置：
            CIFAR(32x32)    → 4 个：[stage24, stage32, stage64, stage160]
            ImageNet(224)   → 5 个：[stem, stage24, stage32, stage64, stage160]
        None 时全部用 3。
        """
        super().__init__()
        self.freq_sep = FrequencySeparation2(side = 256, D0 = T)
        if stem_type == 'auto':
            stem_type = "imagenet" if input_size >= 224 else "cifar"
        stem_downsample = (stem_type == "imagenet")

        cfg = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        downsample_stages = [c for (_, c, _, s) in cfg if s == 2]  # 4 个

        # ---------- 解析 pool_kernels ----------
        num_pos = (1 if stem_downsample else 0) + len(downsample_stages)
        if pool_kernels is None:
            pool_kernels = [3] * num_pos
        pool_kernels = list(pool_kernels)
        if len(pool_kernels) != num_pos:
            raise ValueError(
                f"pool_kernels 长度应为 {num_pos}，当前为 {len(pool_kernels)}。"
                f"（CIFAR 需 4 个；ImageNet 需 5 个，第 1 个给 stem）"
            )

        it = iter(pool_kernels)
        stem_kernel = next(it) if stem_downsample else None
        stage_kernels = {c: next(it) for c in downsample_stages}

        # ---------- Stem ----------
        input_channel = int(round(32 * width_mult))
        stem_layers = [ConvBNReLU_m(in_channels, input_channel, kernel_size = 3, stride = 1, act = act)]
        if stem_downsample:
            stem_layers.append(
                nn.MaxPool2d(stem_kernel, stride = 2,
                             padding = (stem_kernel - 1) // 2)
            )
        features = [nn.Sequential(*stem_layers)]

        # ---------- 倒残差阶段 ----------
        for t, c, n, s in cfg:
            out_ch = int(round(c * width_mult))
            for i in range(n):
                stride = s if i == 0 else 1
                pool_k = stage_kernels[c] if stride == 2 else 3
                features.append(
                    InvertedResidual_m(input_channel, out_ch,
                                     stride = stride, expand_ratio = t,
                                     pool_kernel = pool_k, act = act)
                )
                input_channel = out_ch

        # ---------- 最后 1x1 卷积 ----------
        if last_channel is None:
            last_channel = 1280 if stem_type == "imagenet" else 512
        last_channel = int(round(last_channel * max(1.0, width_mult)))
        features.append(ConvBNReLU_m(input_channel, last_channel, kernel_size = 1, act = act))
        self.features = nn.Sequential(*features)

        # ---------- 分类头 ----------
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(last_channel, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.freq_sep(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)

