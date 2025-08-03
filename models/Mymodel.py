import torch
import torch.nn as nn
from models.hyper.mhnn import MHNNM,MHNN
import torch.nn.functional as F

class Mymodel(nn.Module):
    def __init__(self, num_target, args, att=True, **kwargs):
        super(Mymodel, self).__init__()
        self.args = args
        self.num_target = num_target
        self.modalities = ['seq','stru']
        #self.modalities = ['seq']
        self.cl_dropout = args.cl_dropout
        self.cl_layers_size = args.cl_layers_size
        self.cl_n_layers = args.cl_n_layers
        self.d = args.att_d

        self.bn_seq = nn.BatchNorm1d(num_features=args.seq_lin_hidden[-1]*2)
        self.bn_stru = nn.BatchNorm1d(num_features=args.MLP_hidden*2)
        #self.bn_stru = nn.BatchNorm1d(num_features=args.MLP_hidden)
        rep_dim = []
        self.seq_model = CNN(seq_max_len=args.seq_max_len,seq_in_channels=args.seq_in_channels,
                             seq_init=args.seq_init,seq_maxpool=args.seq_maxpool,seq_conv_dropout=args.seq_conv_dropout,
                             seq_lin_dropout=args.seq_lin_dropout,seq_kernel_size=args.seq_kernel_size,
                             seq_conv_hidden=args.seq_conv_hidden,seq_lin_hidden=args.seq_lin_hidden)

        rep_dim.append(args.seq_lin_hidden[-1]*2)
        self.stru_model = MHNNM(num_target, args)
        rep_dim.append(args.MLP_hidden*2)
        #rep_dim.append(args.MLP_hidden)

        # self.dnn = nn.Sequential(
        #     nn.Linear(1344, 512),
        #     nn.ReLU(),
        #     nn.BatchNorm1d(512),
        #     nn.Dropout(0.3),
        #
        #     nn.Linear(512, 256),
        #     nn.ReLU(),
        #     nn.BatchNorm1d(256),
        #     nn.Dropout(0.2),
        #
        #     nn.Linear(256, 128),
        #     nn.ReLU(),
        #     nn.BatchNorm1d(128),
        #     nn.Dropout(0.1),
        #
        #     nn.Linear(128, 64),
        #     nn.ReLU()
        # )
        self.dnn = nn.Sequential(nn.Linear(1344, 800, bias=True),
                                      nn.Linear(800, 300, bias=True),
                                      nn.Linear(300, 64, bias=True)
                                      )

        self.attention = None
        if att:
            self.attention = MMAttention(d=self.d, input_dims=rep_dim)

        fcl_size_0 = self.d * len(self.modalities) if att else sum(rep_dim)
        if self.cl_layers_size != []:
            fcl_size = self.cl_layers_size
        elif self.cl_n_layers == 1:
            fcl_size = [num_target]
        else:
            fcl_size = [
                           int(num_target + (fcl_size_0 / (2 ** i))) for i in range(1, self.cl_n_layers)
                       ] + [num_target]

        self.fcl = nn.ModuleList([nn.Linear(fcl_size_0, fcl_size[0])])

        if len(fcl_size) > 1:
            for i in range(len(fcl_size) - 1):
                self.fcl.append(nn.BatchNorm1d(fcl_size[i]))
                self.fcl.append(nn.ReLU())
                self.fcl.append(nn.Dropout(self.cl_dropout))
                self.fcl.append(nn.Linear(fcl_size[i], fcl_size[i + 1]))


    def forward(self, graph_data, seq_data, mask=None): # seq_data2:64
            x_seq = seq_data['one_hot']
            mer_3 = seq_data['k_mer_3']
            mer_4 = seq_data['k_mer_4']
            mer_5 = seq_data['k_mer_5']
            mer = torch.cat((mer_3, mer_4, mer_5), dim=1)

            x_stru = graph_data
            x = []
            mer = self.dnn(mer)

            x_seq = self.seq_model(x_seq)
            x_seq = torch.cat((x_seq, mer), dim=1)
            x_seq = self.bn_seq(x_seq)

            x.append(x_seq)


            x_stru = self.stru_model(x_stru)
            x_stru = self.bn_stru(x_stru)
            x.append(x_stru)

            if mask is not None:
                x = [add_mask(x[i], mask[:, i]) for i in range(len(x))]

            if self.attention is not None:
                x, a = self.attention(x)
                x = x.reshape((x.shape[0], -1))
            else:
                x = torch.cat(x, dim=1)
                a = None
            features = x
            for layer in self.fcl:
                x = layer(x)

            if self.attention is None:
                return x, a, features

            return x, a, features



class CNN(nn.Module):
    def __init__(
        self,
        seq_in_channels=15,
        seq_max_len=500,
        seq_kernel_size=10,
        seq_conv_hidden=[256, 256, 256, 256, 256],
        seq_maxpool=[2, 4, 2, 4, 4],
        seq_lin_hidden=[128, 64],
        seq_conv_dropout=0.2,
        seq_lin_dropout=0.2,
        seq_init="xavier_uniform",
        **kwargs,
    ):
        super().__init__()

        self.layers = nn.ModuleDict()

        in_channels = seq_in_channels
        for e, (conv_h, pool_h) in enumerate(zip(seq_conv_hidden, seq_maxpool)):
            self.layers[f"conv_c{e}"] = nn.Conv1d(
                in_channels=in_channels,
                out_channels=conv_h,
                kernel_size=seq_kernel_size,
                padding="same",
            )
            self.layers[f"leakyrelu_c{e}"] = nn.LeakyReLU(0.5)
            self.layers[f"batchnorm_c{e}"] = nn.BatchNorm1d(conv_h)
            self.layers[f"maxpool_c{e}"] = nn.MaxPool1d(pool_h)

            if seq_conv_dropout != 0:
                self.layers[f"dropout_c{e}"] = nn.Dropout(seq_conv_dropout)

            in_channels = conv_h

        self.layers["drop"] = nn.Dropout(0.2)
        self.layers["flatten"] = nn.Flatten()

        in_dim = seq_conv_hidden[-1] * (seq_max_len // seq_conv_hidden[-1])
        for e, lin_h in enumerate(seq_lin_hidden):
            self.layers[f"lin_l{e}"] = nn.Linear(in_dim, lin_h)
            self.layers[f"leakyrelu_l{e}"] = nn.LeakyReLU(0.5)
            self.layers[f"batchnorm_l{e}"] = nn.BatchNorm1d(lin_h)
            if seq_lin_dropout != 0:
                self.layers[f"dropout_l{e}"] = nn.Dropout(seq_lin_dropout)
            in_dim = lin_h

    def forward(self, input_ids, *args, **kwargs):
        x = input_ids.transpose(-1, -2)
        for n, layer in self.layers.items():
            x = layer(x)
        return x

    def _init_xavier_uniform(self, m):
        if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

class MMAttention(nn.Module):
    def __init__(self, d: int, input_dims: list):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(in_dim, d) for in_dim in input_dims])
        self.fcl = nn.Linear(len(input_dims), 1)

    def forward(self, x: list):
        x = [layer(xi) for layer, xi in zip(self.proj, x)]
        x = torch.stack(x, dim=1)
        ca = torch.bmm(x, torch.transpose(x, -2, -1))
        a = F.softmax(
            self.fcl(ca).squeeze(dim=-1) / torch.sqrt(torch.tensor(x.shape[-1])), dim=1
        )
        x = a.unsqueeze(-1) * x
        return x, a


def add_mask(x, mask):
    if len(x) == len(mask):
        return x
    for i in range(len(mask)):
        if mask[i] == 0.0:
            x = torch.cat(
                (x[:i], torch.zeros((1, x.shape[-1]), device=x.device), x[i:])
            )
    return x
