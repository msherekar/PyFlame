import pyflame as pf
from pyflame import nn, optim


# Since Python subclassing of nn.Module has memory management issues with the current bindings,
# we'll build the model using a simple class that doesn't inherit from nn.Module
# For Sequential usage, you'd need to add activation modules in C++ or use a different approach
class MLP:
    """Multi-layer perceptron with ReLU activations."""
    
    def __init__(self):
        self.linear1 = nn.Linear(784, 256)
        self.linear2 = nn.Linear(256, 10)
    
    def __call__(self, x):
        x = self.linear1(x)
        x = pf.relu(x)  # Use functional activation
        x = self.linear2(x)
        return x
    
    def parameters(self):
        """Get all parameters from sub-modules."""
        # Collect parameters - try to avoid list operations that might cause issues
        params1 = self.linear1.parameters()
        params2 = self.linear2.parameters()
        # Combine lists
        all_params = params1 + params2
        return all_params

# Create model
print("Creating model...")
model = MLP()
print("Model created")

# Setup optimizer and loss
print("Getting parameters...")
try:
    params = model.parameters()
    print(f"Got {len(params)} parameters")
    for i, p in enumerate(params):
        print(f"  Param {i}: shape={p.shape}, dtype={p.dtype}")
except Exception as e:
    print(f"Error getting parameters: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("Creating optimizer...")
try:
    optimizer = optim.Adam(params, lr=0.001)
    print("Optimizer created")
except Exception as e:
    print(f"Error creating optimizer: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("Creating loss function...")
loss_fn = nn.CrossEntropyLoss()
print("Loss function created")

# Training step
print("Creating input tensors...")
x = pf.randn([32, 784])  # Batch of inputs

# Create integer labels (randint doesn't exist, so use numpy)
import numpy as np
y_np = np.random.randint(0, 10, size=[32], dtype=np.int32)
y = pf.from_numpy(y_np)  # Convert to PyFlame tensor
print("Input tensors created")

print("Running forward pass...")
optimizer.zero_grad()
output = model(x)
pf.eval(output)  # Evaluate to see actual values
output_np = output.numpy()
print(f"Forward pass complete")
print(f"  Output shape: {output.shape}")
print(f"  Output range: [{output_np.min():.4f}, {output_np.max():.4f}]")
print(f"  First sample logits: {output_np[0][:5]}...")  # Show first 5 logits

print("Computing loss...")
loss = loss_fn(output, y)
pf.eval(loss)  # Evaluate to get the actual value
loss_value = loss.numpy()
print(f"Loss computed: {loss_value:.4f}")

print("Computing gradients...")
# Use autograd.backward instead of loss.backward()
pf.autograd.backward(loss)
print("Gradients computed")

print("Updating parameters...")
optimizer.step()
print("Parameters updated")

# Show some parameter statistics
print("\nParameter statistics:")
for i, param in enumerate(params):
    pf.eval(param)
    param_np = param.numpy()
    print(f"  Param {i}: shape={param.shape}, "
          f"mean={param_np.mean():.6f}, std={param_np.std():.6f}, "
          f"range=[{param_np.min():.4f}, {param_np.max():.4f}]")

print("\n✅ Training step completed successfully!")
