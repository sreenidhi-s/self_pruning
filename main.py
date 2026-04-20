import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt

# ===== MODE CONFIGURATION =====
MODE = "fast"  # options: "fast" or "final"
# - "fast": Quick debugging mode (10k samples, 2 epochs, 2 lambdas) - ~5-10 min runtime
# - "final": Full training mode (20k samples, 5 epochs, 3 lambdas) - ~45-60 min runtime

# --- Part 1: The Prunable Linear Layer ---
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Standard weights and biases [cite: 71]
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        # Learnable gate_scores initialized with small random values (allows pruning from start) [cite: 72, 73]
        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features) * 0.1)

    def forward(self, x):
        # Sigmoid transforms scores to gates [0, 1] [cite: 77]
        gates = torch.sigmoid(self.gate_scores)
        # Element-wise multiplication [cite: 79]
        pruned_weights = self.weight * gates
        return nn.functional.linear(x, pruned_weights, self.bias)

# --- Part 2: The Network Design ---
class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            PrunableLinear(3072, 512), # CIFAR-10 images are 32x32x3 = 3072
            nn.ReLU(),
            PrunableLinear(512, 10)    # 10 classes in CIFAR-10
        )

    def forward(self, x):
        return self.model(x)

    def get_sparsity_loss(self):
        # Sum of sigmoid gates (stronger penalty for more pruning) [cite: 89, 91]
        l1_penalty = 0
        for layer in self.model:
            if isinstance(layer, PrunableLinear):
                l1_penalty += torch.sigmoid(layer.gate_scores).sum()
        return l1_penalty

# --- Part 3: Experiment Execution ---
def train_and_report(lambd, train_loader, test_loader, epochs=5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print(f"\n{'='*70}")
    print(f"Training with Lambda={lambd} | Epochs={epochs}")
    print(f"{'='*70}")
    
    for epoch in range(epochs):
        total_loss = 0
        batch_count = 0
        
        for batch_idx, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            output = model(imgs)
            # Total Loss = Classification + Lambda * Sparsity [cite: 87]
            loss = nn.CrossEntropyLoss()(output, labels) + lambd * model.get_sparsity_loss()
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            batch_count += 1
            
            # Print progress every 100 batches
            if (batch_idx + 1) % 100 == 0:
                avg_loss = total_loss / batch_count
                print(f"  Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {avg_loss:.4f}")
        
        avg_epoch_loss = total_loss / batch_count
        print(f"Epoch {epoch+1}/{epochs} completed | Avg Loss: {avg_epoch_loss:.4f}")

    # Calculate Sparsity Level [cite: 101]
    all_gates = torch.cat([torch.sigmoid(l.gate_scores).flatten() for l in model.model if isinstance(l, PrunableLinear)])
    sparsity = (all_gates < 1e-2).float().mean().item() * 100
    
    # Debug: Print gate value ranges
    gate_min = all_gates.min().item()
    gate_max = all_gates.max().item()
    
    # Calculate Test Accuracy
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            output = model(imgs)
            _, predicted = torch.max(output, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = (correct / total) * 100
    
    print(f"\nResults for Lambda={lambd}:")
    print(f"  Final Sparsity: {sparsity:.2f}% | Test Accuracy: {accuracy:.2f}%")
    print(f"  Gate Range: [{gate_min:.4f}, {gate_max:.4f}]")
    return sparsity, accuracy

if __name__ == "__main__":
    # ===== MODE-BASED CONFIGURATION =====
    if MODE == "fast":
        epochs = 2
        lambdas = [1e-3, 1e-2]
        train_size = 10000
        mode_label = "FAST DEBUG MODE"
    else:  # final
        epochs = 5
        lambdas = [1e-4, 1e-3, 1e-2]
        train_size = 20000
        mode_label = "FINAL TRAINING MODE"
    
    # Print configuration
    print("\n" + "="*70)
    print(f"Running in {mode_label}")
    print("="*70)
    print(f"Training epochs: {epochs}")
    print(f"Lambda values: {lambdas}")
    print(f"Training samples: {train_size}")
    print("="*70)
    
    # Load datasets
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_set = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)
    
    # Subset training data based on mode
    train_subset = Subset(train_set, range(min(train_size, len(train_set))))
    
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False)
    
    print(f"✓ Dataset loaded: {len(train_subset)} training samples, {len(test_set)} test samples\n")
    
    # Run experiments
    results = []
    for l in lambdas:
        sparsity, accuracy = train_and_report(l, train_loader, test_loader, epochs=epochs)
        results.append((l, sparsity, accuracy))
    
    print("\n" + "="*70)
    print("SPARSITY-ACCURACY TRADEOFF RESULTS")
    print("="*70)
    print(f"{'Lambda':<15} {'Sparsity (%)':<20} {'Accuracy (%)':<20}")
    print("-"*70)
    for l, sparsity, accuracy in results:
        print(f"{l:<15} {sparsity:<20.2f} {accuracy:<20.2f}")
    print("="*70)
