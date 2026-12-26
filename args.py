import argparse


def str2bool(v):
    if isinstance(v, bool):
        return v
    v_lower = v.lower()
    if v_lower in ('yes', 'true', 't', 'y', '1'):
        return True
    if v_lower in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_args():
    parser = argparse.ArgumentParser()

    # Dataset
    parser.add_argument('--dataset', type=str, default='Cora',
                        choices=['Cora', 'CiteSeer', 'PubMed', 'Amazon-Photo', 'Amazon-Computers', 'Coauthor-CS', 'ogbn-arxiv'],
                        help='Dataset Name')
    parser.add_argument('--imb_ratio', type=float, default=100,
                        help='Imbalance Ratio')

    # Architecture
    parser.add_argument('--net', type=str, default='GCN',
                        choices=['GCN', 'GAT', 'SAGE'],
                        help='Architecture name')
    parser.add_argument('--n_layer', type=int, default=2,
                        help='Number of GNN layers')
    parser.add_argument('--feat_dim', type=int, default=256,
                        help='Hidden feature dimension')
    parser.add_argument('--n_head', type=int, default=8,
                        help='Number of attention heads in GAT')

    # Loss
    parser.add_argument('--loss_type', type=str, default='ce',
                        help='Loss type')

    # Method
    parser.add_argument('--ens', type=str2bool, default=True,
                        help='Enable GraphENS ego-network synthesis')
    parser.add_argument('--pns', type=str2bool, default=True,
                        help='Enable leak-free Pure Node Selection (PNS)')
    parser.add_argument('--confusion_rate', type=float, default=0.5,
                        help='Node purity threshold r for PNS (nodes with purity >= r are retained)')
    parser.add_argument('--nld_mode', type=str, default='prototype',
                        choices=['prototype', 'lp', 'train_only'],
                        help='Leak-free NLD estimation mode')
    parser.add_argument('--pns_scope', type=str, default='both',
                        choices=['both', 'synthesis'],
                        help='Apply PNS to both train loss and synthesis pool, or synthesis pool only')
    parser.add_argument('--min_keep', type=int, default=1,
                        help='Minimum number of pure nodes retained per class')
    parser.add_argument('--feat_smooth_steps', type=int, default=1,
                        help='Number of label-free feature smoothing steps for prototype NLD')
    parser.add_argument('--soft_nld', type=str2bool, default=False,
                        help='Use soft probabilities instead of hard pseudo-labels in NLD estimation')

    # GraphENS hyperparameters
    parser.add_argument('--keep_prob', type=float, default=0.01,
                        help='Keeping Probability in saliency mixup')
    parser.add_argument('--pred_temp', type=float, default=2,
                        help='Prediction temperature')
    parser.add_argument('--warmup', type=int, default=1,
                        help='Warmup epochs before neighbor sampling')

    # Experiment
    parser.add_argument('--repeat', type=int, default=5,
                        help='Number of repeated runs')
    parser.add_argument('--seed', type=int, default=100,
                        help='Base random seed')

    args = parser.parse_args()
    return args
