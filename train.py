import torch
import torch.nn as nn
import torch.optim as optim
import json

from models import build_model
from data.cifar10 import get_cifar10_loaders
from engine import train_one_epoch, evaluate
from utils.seed import set_seed

def main():
    #basic settings
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device:{device}")

    set_seed(42)

    #create data
    train_loader, test_loader = get_cifar10_loaders(
        root="./data",
        batch_size=128,
        num_workers=4
    )

    #create model
    model = build_model("lightcnn", num_classes=10).to(device)  #改模型要修改的部分

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    #loss/ optimizer/ scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=50, #Maximum number of iterations
        eta_min=1e-5
    )

    # training
    epochs=50
    train_losses = []
    test_accuracies = []

    for epoch in range(epochs):
        loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device
        )
        train_losses.append(loss)

        acc = evaluate(model, test_loader, device)
        test_accuracies.append(acc)

        scheduler.step()

        print(f"Epoch [{epoch + 1}/ {epochs}] | Loss: {loss:.4f} | Acc: {acc:.2f}%")

    # save model
    model_name = "lightcnn_his.pth"   #改模型要修改的部分
    torch.save(model.state_dict(), model_name)
    print(f"Model saved as {model_name}")

    history = {
        "train_loss": train_losses,
        "test_acc": test_accuracies
    }

    with open("history.json", "w") as f:
        json.dump(history, f, indent=4)


if __name__ == "__main__":
    main()
