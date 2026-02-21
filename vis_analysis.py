import numpy as np
import matplotlib.pyplot as plt
import os
import glob

def find_vis_data(root_dir='test_results'):
    # Find the most recent vis_data.npz
    # Pattern: test_results/*_Exp_AMD_CARD_Vis_*/vis_data.npz
    pattern = os.path.join(root_dir, '*_Exp_AMD_CARD_Vis_*', 'vis_data.npz')
    files = glob.glob(pattern)
    if not files:
        # Try generic pattern
        pattern = os.path.join(root_dir, '*', 'vis_data.npz')
        files = glob.glob(pattern)
    
    if not files:
        print("No vis_data.npz found!")
        return None
    
    # Sort by modification time
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]

def plot_scale_weights(scale_weights, save_path):
    # scale_weights: [Batch, Heads, Time, Scales]
    # We take the first sample in batch, and average over heads
    # Result: [Time, Scales]
    
    # Check shape
    if len(scale_weights.shape) == 4:
        data = scale_weights[0] # [Heads, Time, Scales]
        data = np.mean(data, axis=0) # [Time, Scales]
    else:
        # Maybe [Batch, Time, Scales] if heads are merged?
        # Check CARD.py: scale_weights = F.softmax(self.scale_gate(x), dim=-1)
        # x is [B, nvars, H, D] -> scale_weights is [B, nvars, H, Scales]
        # Wait, the shape in CARD.py:
        # B, nvars, H, D = x.shape
        # scale_weights = ... [B, nvars, H, max_scale]
        # So dimensions are [Batch, Variables, Head(Time?), Scales]
        # Wait, H is usually Time/Height in Image, but here?
        # In CARD.py: x = x.permute(0,2,1) in Model.forward.
        # x input is [B, S, C] -> [B, C, S]
        # In DynamicTokenBlend, x is [B, nvars, H, D].
        # Let's re-read CARD.py around line 164.
        # "B, nvars, H, D = x.shape"
        # Where does x come from? 
        # In Attention.forward: output1 = output1.reshape(B,nvars, -1, self.n_heads * self.head_dim)
        # Then passed to dtb.
        # So x is [B, nvars, Time?, D_head?]
        # The 3rd dim is H?
        # In Attention: "output1 = output1.reshape(B,nvars, -1, self.n_heads * self.head_dim)"
        # The -1 is likely the number of tokens (Time / Patch_len).
        # Wait, let's look at `outputs.reshape(b,c,t,-1)` in CARDformer.forward.
        # It seems `nvars` is C (Channel).
        # So x is [B, C, Tokens, D].
        # So dimensions are [Batch, Channel, Tokens, D].
        # scale_weights is [Batch, Channel, Tokens, Scales].
        
        data = scale_weights[0] # [Channel, Tokens, Scales]
        # Average over channels for global view
        data = np.mean(data, axis=0) # [Tokens, Scales]
        
    data = data.T # [Scales, Tokens] for heatmap (Scales on Y)
    
    plt.figure(figsize=(12, 4))
    plt.imshow(data, aspect='auto', cmap='viridis', interpolation='nearest', origin='lower')
    plt.colorbar(label='Weight')
    plt.xlabel('Time Token Index')
    plt.ylabel('Scale (1, 2, 4, 8)')
    plt.yticks(range(data.shape[0]), [f'Scale {2**i}' for i in range(data.shape[0])])
    plt.title('MD-CARD Dynamic Scale Weights (Averaged over Channels)')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved heatmap to {save_path}")

def plot_cas_residual(origin, residual, save_path):
    # origin: [B, C, T, D]
    # residual: [B, C, T, D]
    
    # Pick 1st sample, 1st channel, Average over D (or PCA?)
    # Usually we want to see the feature magnitude correction.
    # Let's take the norm across D dimension.
    
    o_norm = np.linalg.norm(origin[0, 0, :, :], axis=-1) # [T]
    r_norm = np.linalg.norm(residual[0, 0, :, :], axis=-1) # [T]
    final_norm = np.linalg.norm((origin + residual)[0, 0, :, :], axis=-1) # [T]
    
    plt.figure(figsize=(12, 4))
    plt.plot(o_norm, label='Original Feature Norm', alpha=0.7)
    plt.plot(final_norm, label='Refined Feature Norm (After CMR)', alpha=0.7)
    plt.plot(r_norm, label='Residual Magnitude', linestyle='--', alpha=0.5)
    plt.legend()
    plt.title('CMR Refinement Effect (Sample 0, Channel 0)')
    plt.xlabel('Time Token Index')
    plt.ylabel('Feature Norm')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved CAS plot to {save_path}")

def main():
    vis_file = find_vis_data()
    if not vis_file:
        return
    
    print(f"Loading {vis_file}...")
    data = np.load(vis_file)
    
    # Create output dir
    output_dir = 'vis_outputs'
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot MD-CARD Weights (Layer 1 usually more interesting)
    if 'layer_1_scale_weights' in data:
        plot_scale_weights(data['layer_1_scale_weights'], os.path.join(output_dir, 'md_card_weights_layer1.png'))
    elif 'layer_0_scale_weights' in data:
        plot_scale_weights(data['layer_0_scale_weights'], os.path.join(output_dir, 'md_card_weights_layer0.png'))
        
    # Plot CAS Residual
    if 'layer_1_cas_origin' in data and 'layer_1_cas_residual' in data:
        plot_cas_residual(data['layer_1_cas_origin'], data['layer_1_cas_residual'], os.path.join(output_dir, 'cmr_effect_layer1.png'))
    elif 'layer_0_cas_origin' in data:
         plot_cas_residual(data['layer_0_cas_origin'], data['layer_0_cas_residual'], os.path.join(output_dir, 'cmr_effect_layer0.png'))

if __name__ == '__main__':
    main()