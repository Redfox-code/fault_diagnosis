import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
import joblib
from argparse import ArgumentParser
import random

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ====================== 梯度反转层 ======================
class GradientReversal(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return x * self.alpha

    def backward(self, grad_output):
        return grad_output * (-self.alpha)

    def __call__(self, x):
        return super().__call__(x)


# ====================== 完整域适应模型 ======================
class FullDomainAdaptiveModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        # 特征提取器
        self.feat_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
        )
        # 故障分类器
        self.fault_clf = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_classes)
        )
        # 域判别器（带梯度反转）
        self.grad_rev = GradientReversal()
        self.domain_clf = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 2)  # 区分源域/目标域
        )

    def forward(self, x, alpha=1.0, labels=None, domain_mask=None):
        self.grad_rev.alpha = alpha  # 动态调整梯度反转系数
        features = self.feat_extractor(x)  # 共享特征
        fault_logits = self.fault_clf(features)  # 故障预测

        # 域判别（使用梯度反转）
        domain_input = self.grad_rev(features)
        domain_logits = self.domain_clf(domain_input)  # 域判别输出

        return fault_logits, domain_logits, features


# ====================== 原型对齐模块（跨域特征对齐） ======================
class PrototypeAlignment(nn.Module):
    def __init__(self, num_classes, feat_dim, conf_threshold=0.8):
        super().__init__()
        self.prototypes = nn.Parameter(torch.zeros(num_classes, feat_dim))  # 类别原型
        nn.init.xavier_normal_(self.prototypes)  # 初始化
        self.conf_threshold = conf_threshold  # 高置信度阈值
        self.num_classes = num_classes

    def forward(self, features, labels, domain_mask, fault_clf, temp=0.1):
        # 分离源域/目标域特征
        src_mask = (domain_mask == 0)  # 源域（有标签）
        tgt_mask = (domain_mask == 1)  # 目标域（无标签）

        src_feat = features[src_mask]
        src_labels = labels[src_mask].clamp(0, self.num_classes - 1)  # 源域真实标签
        tgt_feat = features[tgt_mask]  # 目标域特征

        # 计算源域原型（基于真实标签）
        src_prototypes = []
        for c in range(self.num_classes):
            class_mask = (src_labels == c)
            if class_mask.sum() > 0:
                src_prototypes.append(src_feat[class_mask].mean(dim=0))  # 同类特征均值
            else:
                src_prototypes.append(self.prototypes[c])  # 无样本时用初始化原型
        src_prototypes = torch.stack(src_prototypes).to(features.device)

        # 计算目标域原型（基于高置信度伪标签）
        tgt_prototypes = []
        if tgt_feat.size(0) > 0:
            with torch.no_grad():
                tgt_logits = fault_clf(tgt_feat)  # 目标域预测
                tgt_probs = torch.softmax(tgt_logits, dim=1)
                tgt_pseudo = torch.argmax(tgt_probs, dim=1)  # 伪标签
                tgt_max_prob = tgt_probs.max(dim=1)[0]  # 最大概率

            # 过滤低置信度样本
            high_conf_mask = (tgt_max_prob > self.conf_threshold)
            tgt_feat_high_conf = tgt_feat[high_conf_mask]
            tgt_pseudo_high_conf = tgt_pseudo[high_conf_mask]

            # 目标域原型计算
            for c in range(self.num_classes):
                class_mask = (tgt_pseudo_high_conf == c)
                if class_mask.sum() > 0:
                    tgt_prototypes.append(tgt_feat_high_conf[class_mask].mean(dim=0))
                else:
                    tgt_prototypes.append(self.prototypes[c])
        else:
            tgt_prototypes = [self.prototypes[c] for c in range(self.num_classes)]
        tgt_prototypes = torch.stack(tgt_prototypes).to(features.device)

        # 原型对比损失（源域与目标域原型对齐）
        sim_matrix = torch.nn.functional.cosine_similarity(
            src_prototypes.unsqueeze(1),
            tgt_prototypes.unsqueeze(0),
            dim=-1
        )  # (num_classes, num_classes) 相似度矩阵
        targets = torch.arange(self.num_classes).to(features.device)  # 对角线为正样本
        loss = torch.nn.functional.cross_entropy(sim_matrix / temp, targets)  # 对比损失

        # 更新原型（指数移动平均）
        self.prototypes.data = 0.9 * self.prototypes.data + 0.1 * src_prototypes.detach()

        # 打印高置信度比例（调试用）
        if tgt_feat.size(0) > 0 and self.training and (torch.rand(1) < 0.1):
            high_conf_ratio = high_conf_mask.sum().item() / tgt_feat.size(0)
            print(f"[原型对齐] 目标域高置信度样本比例: {high_conf_ratio:.2%}")

        return loss


# ====================== 数据加载 ======================
def load_data(args):
    # 加载多个源域数据（3种载荷）并合并
    X_source_list = []
    y_source_list = []
    for path in args.source_paths:
        df = pd.read_csv(path)
        X = df.iloc[:, :-1].values.astype(np.float32)  # 特征
        y = df.iloc[:, -1].values.astype(np.int64)  # 标签
        X_source_list.append(X)
        y_source_list.append(y)
    X_source = np.vstack(X_source_list)  # 合并所有源域特征
    y_source = np.hstack(y_source_list)  # 合并所有源域标签

    # 标签统一映射（确保16类故障标签为0-15连续整数）
    unique_labels = np.unique(y_source)
    # if len(unique_labels) != 16:
    #     raise ValueError(f"源域故障类型数量应为16，实际为{len(unique_labels)}")
    label_map = {label: i for i, label in enumerate(unique_labels)}
    y_source = np.array([label_map[label] for label in y_source])
    args.num_classes = 18  # 固定为16类

    # 加载目标域数据（含真实标签）
    df_target = pd.read_csv(args.target_path)
    X_target = df_target.iloc[:, :-1].values.astype(np.float32)  # 特征
    y_target = df_target.iloc[:, -1].values.astype(np.int64)  # 真实标签
    # 目标域标签映射（与源域保持一致）
    y_target = np.array([label_map[label] for label in y_target])

    # 划分源域训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_source, y_source, test_size=args.test_size, stratify=y_source, random_state=args.seed
    )

    # 数据标准化（用源域训练集拟合scaler）
    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_target = scaler.transform(X_target)  # 目标域用源域scaler标准化

    # 保存scaler
    os.makedirs(args.output_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(args.output_dir, "scaler.pkl"))

    # 打印数据信息
    print(f"数据加载完成:")
    print(f"- 合并源域: {X_source.shape} 样本, 16类故障")
    print(f"- 源域训练集: {X_train.shape}, 验证集: {X_val.shape}")
    print(f"- 目标域（含标签）: {X_target.shape} 样本")
    return (X_train, y_train), (X_val, y_val), (X_target, y_target)  # 返回目标域标签


# ====================== 评估函数（核心指标计算） ======================
def evaluate(model, loader, device, num_classes):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device).long()
            y = torch.clamp(y, 0, num_classes - 1)

            logits, _, _ = model(x)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    acc = correct / total if total > 0 else 0.0
    f1 = f1_score(all_labels, all_preds, average='macro') if total > 0 else 0.0
    return acc, f1


# ====================== 目标域预测函数 ======================
def predict_target_labels(model, loader, device):
    model.eval()
    all_preds = []
    all_probs = []
    with torch.no_grad():
        for x in loader:
            x = x[0].to(device)  # 目标域数据加载器返回的是单元素元组
            logits, _, _ = model(x)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    return np.array(all_preds), np.array(all_probs)


# ====================== 目标域指标计算 ======================
def calculate_target_metrics(probs, conf_threshold=0.8):
    max_probs = probs.max(axis=1)
    high_conf_ratio = np.mean(max_probs > conf_threshold)  # 高置信度样本比例
    eps = 1e-8
    entropy = -np.sum(probs * np.log(probs + eps), axis=1).mean()  # 平均预测熵
    return high_conf_ratio, entropy


# ====================== 训练曲线可视化（含所有损失） ======================
def plot_training_curves(history, save_path):
    plt.figure(figsize=(14, 6))

    # 准确率曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['epoch'], history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_epochs'], history['val_acc'], 'o-', label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training & Validation Accuracy (Full Model)')
    plt.legend()
    plt.grid(True)

    # 损失曲线（含所有模块损失）
    plt.subplot(1, 2, 2)
    plt.plot(history['epoch'], history['total_loss'], label='Total Loss')
    plt.plot(history['epoch'], history['task_loss'], label='Task Loss')
    plt.plot(history['epoch'], history['domain_loss'], label='Domain Loss')
    plt.plot(history['epoch'], history['proto_loss'], label='Prototype Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Curves (Full Model)')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_curves.png'))
    plt.close()


# ====================== 固定随机种子 ======================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ====================== 参数解析 ======================
def parse_args():
    parser = ArgumentParser(description='Multi-source Domain Adaptive Model for Fault Diagnosis')
    # 数据路径：支持多个源域文件（3种载荷）
    parser.add_argument('--source_paths', type=str, nargs='+',
                        default=["C:\\Users\\24924\\Desktop\\新建文件夹 (2)\\train_features_migration.csv"],
                        help='Source domain data paths (CSV files, multiple loads)')
    parser.add_argument('--target_path', type=str,
                        default="C:\\Users\\24924\\Desktop\\新建文件夹 (2)\\test_features_migration_labels.csv",
                        help='Target domain data path (CSV with labels)')
    parser.add_argument('--output_dir', type=str, default="multi_source_results",
                        help='Directory to save results')

    # 模型参数
    parser.add_argument('--input_dim', type=int, default=6, help='Input feature dimension')
    parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden layer dimension')
    parser.add_argument('--proto_conf_thresh', type=float, default=0.8,
                        help='Confidence threshold for target prototype')

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--test_size', type=float, default=0.2, help='Validation split ratio')
    parser.add_argument('--seed', type=int, default=3407, help='Random seed')

    # 损失权重
    parser.add_argument('--proto_weight', type=float, default=0.5, help='Prototype loss weight')
    parser.add_argument('--domain_weight', type=float, default=0.01, help='Domain loss weight')
    parser.add_argument('--proto_temp', type=float, default=0.1, help='Prototype contrast temperature')

    # 调试参数
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--use_cpu', action='store_true', help='Force use CPU')

    return parser.parse_args()


# ====================== 训练函数 ======================
def train(args, output_dir):
    # 固定随机种子
    seed_everything(args.seed)

    # 数据加载（含目标域标签）
    (X_train, y_train), (X_val, y_val), (X_target, y_target) = load_data(args)

    # 数据加载器
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2
    )

    target_dataset = TensorDataset(torch.from_numpy(X_target))  # 用于训练时的域适应（无标签输入）
    target_loader = DataLoader(
        target_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2
    )

    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=512, shuffle=False, num_workers=2
    )

    # 目标域评估加载器（含真实标签，用于计算准确率）
    target_eval_dataset = TensorDataset(torch.from_numpy(X_target), torch.from_numpy(y_target))
    target_eval_loader = DataLoader(
        target_eval_dataset, batch_size=512, shuffle=False, num_workers=2
    )

    # 初始化模型与组件
    model = FullDomainAdaptiveModel(args.input_dim, args.hidden_dim, args.num_classes).to(device)
    proto_align = PrototypeAlignment(
        num_classes=args.num_classes,
        feat_dim=args.hidden_dim // 2,  # 与特征提取器输出维度一致
        conf_threshold=args.proto_conf_thresh
    ).to(device)
    optimizer = optim.AdamW(
        list(model.parameters()) + list(proto_align.parameters()),
        lr=args.lr,
        weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 训练记录
    best_val_acc = 0.0
    train_metrics = {
        'epoch': [], 'train_acc': [], 'total_loss': [],
        'task_loss': [], 'domain_loss': [], 'proto_loss': []
    }
    val_metrics = {'val_epoch': [], 'val_acc': [], 'val_f1': []}

    # 训练循环
    for epoch in range(args.epochs):
        model.train()
        proto_align.train()
        epoch_total_loss = 0.0
        epoch_task_loss = 0.0
        epoch_domain_loss = 0.0
        epoch_proto_loss = 0.0
        correct = 0
        total = 0
        alpha = min(1.0, 2.0 * (epoch + 1) / args.epochs)  # 动态调整梯度反转系数

        target_iter = iter(target_loader)
        for src_x, src_y in train_loader:
            try:
                tgt_x, = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                tgt_x, = next(target_iter)

            # 数据预处理
            src_x, src_y = src_x.to(device), src_y.to(device).long()
            tgt_x = tgt_x.to(device)
            batch_size = src_x.size(0)
            src_y = torch.clamp(src_y, 0, args.num_classes - 1)

            # 混合源域与目标域数据
            mixed_x = torch.cat([src_x, tgt_x], dim=0)
            mixed_domain = torch.cat([
                torch.zeros(batch_size, dtype=torch.long, device=device),  # 源域标记0
                torch.ones(batch_size, dtype=torch.long, device=device)  # 目标域标记1
            ], dim=0)
            mixed_labels = torch.cat([
                src_y,  # 源域真实标签
                torch.full((batch_size,), -1, dtype=torch.long, device=device)  # 目标域无标签
            ], dim=0)

            # 前向传播
            optimizer.zero_grad()
            fault_logits, domain_logits, features = model(
                mixed_x, alpha=alpha, labels=mixed_labels, domain_mask=mixed_domain
            )

            # 计算所有损失
            task_loss = torch.nn.functional.cross_entropy(fault_logits[:batch_size], src_y)  # 分类损失
            domain_loss = torch.nn.functional.cross_entropy(domain_logits, mixed_domain)  # 领域损失
            proto_loss = proto_align(  # 原型对齐损失
                features=features, labels=mixed_labels, domain_mask=mixed_domain,
                fault_clf=model.fault_clf, temp=args.proto_temp
            )

            # 动态调整损失权重
            if task_loss.item() > 0.5:  # 分类损失大时，降低其他损失权重
                lambda_domain = args.domain_weight * 0.5
                lambda_proto = args.proto_weight * 0.5
            elif task_loss.item() > 0.2:
                lambda_domain = args.domain_weight
                lambda_proto = args.proto_weight
            else:  # 分类损失小时，增强域对齐和原型对齐
                lambda_domain = args.domain_weight * 2.0
                lambda_proto = args.proto_weight * 2.0

            total_loss = task_loss + lambda_domain * domain_loss + lambda_proto * proto_loss
            total_loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(proto_align.parameters()), 1.0)
            optimizer.step()

            # 统计指标
            epoch_total_loss += total_loss.item() * batch_size
            epoch_task_loss += task_loss.item() * batch_size
            epoch_domain_loss += domain_loss.item() * batch_size
            epoch_proto_loss += proto_loss.item() * batch_size
            _, preds = torch.max(fault_logits[:batch_size], 1)
            correct += (preds == src_y).sum().item()
            total += batch_size

        scheduler.step()

        # 记录训练指标
        avg_total_loss = epoch_total_loss / total
        avg_task_loss = epoch_task_loss / total
        avg_domain_loss = epoch_domain_loss / total
        avg_proto_loss = epoch_proto_loss / total
        train_acc = correct / total
        train_metrics['epoch'].append(epoch + 1)
        train_metrics['train_acc'].append(train_acc)
        train_metrics['total_loss'].append(avg_total_loss)
        train_metrics['task_loss'].append(avg_task_loss)
        train_metrics['domain_loss'].append(avg_domain_loss)
        train_metrics['proto_loss'].append(avg_proto_loss)

        # 验证
        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs:
            val_acc, val_f1 = evaluate(model, val_loader, device, args.num_classes)
            val_metrics['val_epoch'].append(epoch + 1)
            val_metrics['val_acc'].append(val_acc)
            val_metrics['val_f1'].append(val_f1)

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'proto_state_dict': proto_align.state_dict(),
                    'val_acc': best_val_acc,
                    'epoch': epoch + 1
                }, os.path.join(output_dir, "best_model.pth"))

        # 打印日志
        if (epoch + 1) % 10 == 0 or (epoch + 1) == args.epochs:
            print(f"Epoch {epoch + 1}/{args.epochs} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | "
                  f"Total Loss: {avg_total_loss:.4f}")

    # 加载最佳模型评估目标域
    best_ckpt = torch.load(os.path.join(output_dir, "best_model.pth"))
    model.load_state_dict(best_ckpt['model_state_dict'])

    # 目标域预测指标
    target_preds, target_probs = predict_target_labels(model, target_loader, device)
    high_conf_ratio, pred_entropy = calculate_target_metrics(target_probs, args.proto_conf_thresh)

    # 目标域准确率（使用真实标签）
    target_acc, target_f1 = evaluate(model, target_eval_loader, device, args.num_classes)

    # 最终验证指标
    val_acc, val_f1 = evaluate(model, val_loader, device, args.num_classes)

    # 保存结果
    results = {
        'val_acc': val_acc,
        'val_f1': val_f1,
        'target_acc': target_acc,
        'target_f1': target_f1,
        'target_high_conf_ratio': high_conf_ratio,
        'target_pred_entropy': pred_entropy,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics
    }
    pd.to_pickle(results, os.path.join(output_dir, "results.pkl"))

    return results


# ====================== 主流程 ======================
def main():
    args = parse_args()
    if args.use_cpu:
        global device
        device = torch.device("cpu")
    print(f"使用设备: {device}")

    # 创建输出目录
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    print(f"实验结果将保存至: {output_dir}")

    # 训练完整模型
    print("\n===== 开始训练多源域适应模型 =====")
    results = train(args, output_dir)
    print(f"训练完成! 最佳验证准确率: {results['val_acc']:.4f}")

    # 保存核心指标
    with open(os.path.join(output_dir, "summary_metrics.txt"), 'w') as f:
        f.write("===== 多源域适应模型 - 核心性能指标 =====\n")
        f.write(f"源域验证集准确率: {results['val_acc']:.4f}\n")
        f.write(f"源域验证集F1分数: {results['val_f1']:.4f}\n")
        f.write(f"目标域准确率: {results['target_acc']:.4f}\n")
        f.write(f"目标域F1分数: {results['target_f1']:.4f}\n")
        f.write(f"目标域高置信度比例: {results['target_high_conf_ratio']:.2%}\n")
        f.write(f"目标域预测熵: {results['target_pred_entropy']:.4f}\n")

    print("\n===== 实验结果 =====")
    print(f"源域验证集准确率: {results['val_acc']:.4f}")
    print(f"源域验证集F1分数: {results['val_f1']:.4f}")
    print(f"目标域准确率: {results['target_acc']:.4f}")
    print(f"目标域F1分数: {results['target_f1']:.4f}")
    print(f"目标域高置信度比例: {results['target_high_conf_ratio']:.2%}")
    print(f"目标域预测熵: {results['target_pred_entropy']:.4f}")

    # 绘制训练曲线
    plot_data = {
        'epoch': results['train_metrics']['epoch'],
        'train_acc': results['train_metrics']['train_acc'],
        'total_loss': results['train_metrics']['total_loss'],
        'task_loss': results['train_metrics']['task_loss'],
        'domain_loss': results['train_metrics']['domain_loss'],
        'proto_loss': results['train_metrics']['proto_loss'],
        'val_epochs': results['val_metrics']['val_epoch'],
        'val_acc': results['val_metrics']['val_acc']
    }
    plot_training_curves(plot_data, output_dir)
    print(f"训练曲线已保存至: {output_dir}/training_curves.png")

    # 保存参数配置
    with open(os.path.join(output_dir, "args_config.txt"), 'w') as f:
        for arg, value in vars(args).items():
            f.write(f"{arg}: {value}\n")

    print("\n所有流程完成!")


if __name__ == "__main__":
    main()
