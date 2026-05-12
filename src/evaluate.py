import torch

@torch.no_grad()
def evaluate(model, data):
    model.eval()

    out, embeddings = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)

    accs = []

    for mask in [data.train_mask, data.val_mask, data.test_mask]:
        correct = (pred[mask] == data.y[mask]).sum()
        acc = int(correct) / int(mask.sum())
        accs.append(acc)

    return accs, pred, embeddings