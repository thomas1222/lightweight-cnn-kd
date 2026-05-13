import torch
import torch.nn as nn
import torch.optim as optim
import json

from models import build_model
from data.cifar10 import get_cifar10_loaders
from engine import evaluate
from engine_kd import train_one_epoch_kd
from utils.seed import set_seed


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"using device: {device}")

    set_seed(42)

    train_loader, test_loader = get_cifar10_loaders(
        root="./data",
        batch_size=128,
        num_workers=4
    )

    #teacher
    teacher = build_model("resnet18", num_classes=10).to(device)
    teacher.load_state_dict(torch.load("resnet18.pth", map_location=device))
    teacher.eval()

    teacher_acc = evaluate(teacher, test_loader, device)
    print(f"Teacher accuracy: {teacher_acc:.2f}%")

    #student
    student = build_model("lightcnn", num_classes=10).to(device)  #改模型要修改的部分

    total_params = sum(p.numel() for p in student.parameters())
    print(f"Student parameters: {total_params:,}")

    ce_criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    optimizer = optim.AdamW(
        student.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=50,
        eta_min=1e-5
    )

    epochs = 50
    train_losses = []
    test_accuracies = []

    temperature = 4.0
    alpha = 0.7

    best_acc = 0.0

    for epoch in range(epochs):
        loss = train_one_epoch_kd(
            student=student,
            teacher=teacher,
            dataloader=train_loader,
            ce_criterion=ce_criterion,
            optimizer=optimizer,
            device=device,
            temperature=temperature,
            alpha=alpha
        )

        train_losses.append(loss)

        acc = evaluate(student, test_loader, device)
        test_accuracies.append(acc)


        scheduler.step()

        if acc > best_acc:
            best_acc = acc
            torch.save(student.state_dict(), "lightcnn_kd_best.pth") #改模型要修改的部分

        print(
            f"Epoch [{epoch + 1} / {epochs} ] |"
            f"Loss: {loss:.4f} |"
            f"Acc: {acc:.2f}% |"
            f"Best: {best_acc:.2f}%"
        )

    torch.save(student.state_dict(), "lightcnn_kd_last.pth") #改模型要修改的部分
    print(f"KD training finished. Best acc: {best_acc:.2f}%")

    history = {
        "train_loss": train_losses,
        "test_acc": test_accuracies
    }

    with open("history.json", "w") as f:
        json.dump(history, f, indent=4)


if __name__ == "__main__":
    main()