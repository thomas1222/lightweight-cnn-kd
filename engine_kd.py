import torch
import torch.nn.functional as F

def train_one_epoch_kd(
        student,
        teacher,
        dataloader,
        ce_criterion,
        optimizer,
        device,
        temperature=4.0,
        alpha=0.7
):
    student.train()
    teacher.eval()

    total_loss = 0.0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        student_logits = student(inputs)

        with torch.no_grad():
            teacher_logits = teacher(inputs)

        ce_loss = ce_criterion(student_logits, labels)

        kd_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.softmax(teacher_logits / temperature, dim=1),
            reduction='batchmean',
        ) * (temperature ** 2)

        loss = alpha * ce_loss + (1 - alpha) * kd_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)