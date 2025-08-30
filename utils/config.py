import argparse
import torch

parser = argparse.ArgumentParser(description='Configuration for a GAT-based SLU Model')

# --- Dataset and General Parameters ---
parser.add_argument('--data_dir', '-dd', help='Dataset file path', type=str, default='./data/MixSNIPS_clean')
parser.add_argument('--save_dir', '-sd', help='Directory to save models', type=str, default='./save/MixSNIPS_model')
parser.add_argument('--load_dir', '-ld', help='Directory to load models from', type=str, default=None)
parser.add_argument('--log_dir', '-lod', help='Directory to save logs', type=str, default='./log/MixSNIPS_model')
parser.add_argument('--log_name', '-ln', help='Log file name', type=str, default='training_log.txt')
parser.add_argument("--random_state", '-rs', help='Random seed', type=int, default=577)
parser.add_argument('--gpu', '-g', action='store_true', help='Use GPU if available', default=torch.cuda.is_available())
parser.add_argument('--padding_idx', help='Index of the padding token', type=int, default=0)

# --- Training Parameters ---
parser.add_argument('--early_stop', action='store_true', help='Enable early stopping', default=True)
parser.add_argument('--patience', '-pa', help='Patience for early stopping', type=int, default=10)
parser.add_argument('--num_epoch', '-ne', help='Number of training epochs', type=int, default=50)
# todo
parser.add_argument('--batch_size', '-bs', help='Batch size for training', type=int, default=24)

# todo
parser.add_argument('--l2_penalty', '-l2p', help='L2 regularization penalty',
                    type=float, default=0.1)
parser.add_argument("--pretrained_learning_rate", '-plr', help='Initial learning rate',
                    type=float, default=0.000005)
parser.add_argument("--learning_rate", '-lr', help='Initial learning rate',
                    type=float, default=0.000015)
parser.add_argument('--dropout_rate', '-dr', help='General dropout rate for all modules',
                    type=float, default=0.4)

# todo
parser.add_argument("--sharpen_temperature", '-st', help='Sharpen temperature', type=float,
                    default=0.35)
parser.add_argument("--aux_loss_alpha", '-ala', help='aux loss alpha ', type=float,
                    default=0.001) #

parser.add_argument('--slot_loss_alpha', '-sla', help='Weight for slot loss',
                    type=float, default=0.2)
parser.add_argument('--intent_loss_alpha', '-ila', help='Weight for intent loss',
                    type=float, default=0.8)
parser.add_argument('--intent_threshold', '-ithr', help='Threshold for binarizing intent probabilities during evaluation',
                    type=float, default=0.7)

# --- Model Architecture Parameters ---
parser.add_argument('--embedding_dim', '-ed', help='Embedding dimension', type=int, default=256)
parser.add_argument('--max_seq_len', '-msl', help='Maximum sequence length for Positional Encoding', type=int, default=80)
parser.add_argument('--d_model', '-dm', help='Core model dimension (word embedding, hidden states)', type=int, default=768)
parser.add_argument('--d_ff_multiplier', '-dffm', help='Multiplier for d_model to get FFN intermediate dim',
                    type=int, default=8/3)

# --- Encoder Parameters ---
parser.add_argument('--n_layers_encoder', '-nle', help='Number of Transformer Encoder layers',
                    type=int, default=0)
parser.add_argument('--n_heads_encoder', '-nhe', help='Number of attention heads in Encoder',
                    type=int, default=3)

# --- Interaction Module (GAT) Parameters ---
parser.add_argument('--n_layers_gat', '-nlg', help='Number of GAT layers in the interaction module',
                    type=int, default=2)
parser.add_argument('--n_heads_gat', '-nhg', help='Number of attention heads in GAT',
                    type=int, default=8)

args = parser.parse_args()

# Ensure GPU is used if specified and available
if args.gpu and not torch.cuda.is_available():
    print("Warning: GPU was requested but is not available. Using CPU instead.")
    args.gpu = False
elif not args.gpu and torch.cuda.is_available():
    print("Information: GPU is available but not requested. Using CPU. Add -g or --gpu to use GPU.")

print("--- Parsed Configuration ---")
for arg_name, value in sorted(vars(args).items()):
    print(f"  {arg_name}: {value}")
print("--------------------------")