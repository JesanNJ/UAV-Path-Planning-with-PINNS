import torch
import sys
sys.path.append('D:\Lalu_project')
from models.pinn import PINN

# Load the checkpoint
checkpoint_path = 'training/training/logs/latest_checkpoint.pth'
checkpoint = torch.load(checkpoint_path, map_location='cpu')

print("Keys in checkpoint:")
for key in checkpoint.keys():
    print(f"  {key}")

if 'model_state_dict' in checkpoint:
    state_dict = checkpoint['model_state_dict']
    print("\nKeys in model_state_dict:")
    for key in state_dict.keys():
        print(f"  {key}")
else:
    print("No model_state_dict in checkpoint")

# Create a new model and get its state dict
model = PINN()
print("\nKeys in new model's state_dict:")
model_state_dict = model.state_dict()
for key in model_state_dict.keys():
    print(f"  {key}")

# Now, let's see if we can map the checkpoint keys to the model keys by removing a prefix?
# The checkpoint keys seem to start with 'network.' while the model expects 'net.'?
# Actually, the model's state_dict keys are like:
#   net.0.linear.weight
#   net.0.linear.bias
#   net.1.linear.weight
#   ...
#   net.5.linear.weight
#   net.5.linear.bias
#   net.6.weight   (the last linear layer)
#   net.6.bias

# The checkpoint keys are like:
#   network.0.weight
#   network.0.bias
#   network.2.weight
#   network.2.bias
#   ...
#   network.6.weight
#   network.6.bias

# It seems that the checkpoint was saved from a model that was a simple nn.Sequential of linear layers?
# Or perhaps the model was defined differently at the time of training.

# Let's try to map by replacing 'network.' with 'net.' and then inserting '.linear' for the weight and bias keys?
# But note: the checkpoint has keys for every two indices? Actually, the checkpoint has:
#   network.0, network.2, network.4, network.6 for weights and biases?
#   and then the same for the biases? Actually, we saw both weight and bias for each.

# Wait, the checkpoint has:
#   network.0.weight, network.0.bias
#   network.2.weight, network.2.bias
#   network.4.weight, network.4.bias
#   network.6.weight, network.6.bias

# This suggests that the model that was saved had only 4 layers? (indices 0,2,4,6) but our model has 7 layers (0 to 6).

# Alternatively, the model that was saved was a Siren with hidden_layers=5?
# Let's count:
#   In the Siren model, we have:
#       input layer (index0 in net): SirenLayer -> linear
#       then 5 hidden layers (indices 1 to 5): each SirenLayer -> linear
#       then output layer (index6): linear
#   So total linear layers: 7 (indices 0 to 6).

# The checkpoint has keys for indices 0,2,4,6 -> which are every other layer.

# This suggests that the model that was saved was not the Siren model but perhaps a different architecture.

# Let's look at the checkpoint's state_dict values to see the shapes.

print("\nShapes in checkpoint state_dict:")
for key in state_dict.keys():
    print(f"  {key}: {state_dict[key].shape}")

print("\nShapes in new model state_dict:")
for key in model_state_dict.keys():
    print(f"  {key}: {model_state_dict[key].shape}")