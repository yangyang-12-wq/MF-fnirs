import argparse
import copy
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from data_loader import RestingDataModule
from model import GCN, GCL, AGG
from graph_learner import ATT_learner
from utils import *
from params import *
from augment import *
from sklearn.cluster import KMeans
from kmeans_pytorch import kmeans as KMeans_py
from sklearn.metrics import f1_score
from utils_graph_build import build_intra_region_view_mi, build_global_view

import random

EOS = 1e-10
args = set_params()

class Experiment:
    def __init__(self):
        super(Experiment, self).__init__()
        self.training = False

    def setup_seed(self, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        np.random.seed(seed)
        random.seed(seed)


    def test_cls(self, model, mask, features, labels):
        logits = model(features)
        logp = F.log_softmax(logits, 1)
        loss = F.nll_loss(logp[mask], labels[mask], reduction='mean')
        test_accu = accuracy(logp[mask], labels[mask])

        preds = torch.argmax(logp, dim=1)
        test_f1_macro = torch.tensor(f1_score(labels[mask].cpu(), preds[mask].cpu(), average='macro'))
        test_f1_micro = torch.tensor(f1_score(labels[mask].cpu(), preds[mask].cpu(), average='micro'))

        return loss, test_accu, test_f1_macro, test_f1_micro

    def loss_cls(self, model, mask, features, labels):
        logits = model(features)
        logp = F.log_softmax(logits, 1)
        loss = F.nll_loss(logp[mask], labels[mask], reduction='mean')
        accu = accuracy(logp[mask], labels[mask])
        return loss, accu

    def evaluate_adj_by_cls(self, Adj, features, nfeats, labels, nclasses, train_mask, val_mask, test_mask, args):

        model = GCN(in_channels=nfeats, hidden_channels=args.hidden_dim_cls, out_channels=nclasses, num_layers=args.nlayers_cls,
                    dropout=args.dropout_cls, dropout_adj=args.dropedge_cls, Adj=Adj, sparse=args.sparse)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_cls, weight_decay=args.w_decay_cls)

        bad_counter = 0
        best_val = 0
        best_model = None

        if torch.cuda.is_available():
            model = model.cuda()
            train_mask = train_mask.cuda()
            val_mask = val_mask.cuda()
            test_mask = test_mask.cuda()
            features = features.cuda()
            labels = labels.cuda()

        for epoch in range(1, args.epochs_cls + 1):
            model.train()
            loss, train_accu = self.loss_cls(model, train_mask, features, labels)
            optimizer.zero_grad()
            loss.backward()

            optimizer.step()

            if epoch % 10 == 0:
                model.eval()
                val_loss, val_accu = self.loss_cls(model, val_mask, features, labels)
                if val_accu > best_val:
                    bad_counter = 0
                    best_val = val_accu
                    best_model = copy.deepcopy(model)
                else:
                    bad_counter += 1

                if bad_counter >= args.patience_cls:
                    break
        best_model.eval()
        test_loss, test_accu, test_f1_macro, test_f1_micro = self.test_cls(best_model, test_mask, features, labels)
        return best_val, test_accu, test_f1_macro, test_f1_micro

    def loss_discriminator(self, discriminator, model, specific_graph_learner, features, view_features, adjs, optimizer_discriminator):

        optimizer_discriminator.zero_grad()

        learned_specific_adjs = []
        for i in range(len(adjs)):
            specific_adjs_embedding = specific_graph_learner[i](view_features[i])
            learned_specific_adj = specific_graph_learner[i].graph_process(specific_adjs_embedding)
            learned_specific_adjs.append(learned_specific_adj)

        z_specific_adjs = [model(features, learned_specific_adjs[i]) for i in range(len(adjs))]

        adjs_aug = graph_generative_augment(adjs, features, discriminator, sparse=args.sparse)
        z_aug_adjs = [model(features, adjs_aug[i]) for i in range(len(adjs))]
        loss_dis = discriminator.cal_loss_dis(z_aug_adjs, z_specific_adjs, view_features)

        loss_dis.backward()
        optimizer_discriminator.step()
        return loss_dis

    def loss_gcl(self, model, specific_graph_learner, fused_graph_learner, features, view_features, adjs,
                 optimizer, discriminator=None):
        optimizer.zero_grad()

        learned_specific_adjs = []
        for i in range(len(adjs)):
            specific_adjs_embedding = specific_graph_learner[i](view_features[i])
            learned_specific_adj = specific_graph_learner[i].graph_process(specific_adjs_embedding)
            learned_specific_adjs.append(learned_specific_adj)

        fused_embedding = fused_graph_learner(torch.cat(view_features, dim=1))
        learned_fused_adj = fused_graph_learner.graph_process(fused_embedding)
        z_specific_adjs = [model(features, learned_specific_adjs[i]) for i in range(len(adjs))]
        z_fused_adj = model(features, learned_fused_adj)

        if args.augment_type == 'random':
            adjs_aug = [edge_deletion(adj.cpu().numpy(), args.dropedge_rate) if not args.sparse else adj for adj in adjs]
            adjs_aug = [torch.from_numpy(adj).float().to(device) if not args.sparse else adj for adj in adjs_aug]
        elif args.augment_type == 'generative':
            adjs_aug = graph_generative_augment(adjs, features, discriminator, sparse=args.sparse)
        if args.sparse:
            for i in range(len(adjs)):
                adjs_aug[i].edata['w'] = adjs_aug[i].edata['w'].detach()
        else:
            adjs_aug = [a.detach() for a in adjs_aug]
        z_aug_adjs = [model(features, adjs_aug[i]) for i in range(len(adjs))]


        if args.contrast_batch_size:
            node_idxs = list(range(features.shape[0]))
            random.shuffle(node_idxs)
            batches = split_batch(node_idxs, args.contrast_batch_size)
            loss = 0
            for batch in batches:
                weight = len(batch) / features.shape[0]
                loss += model.cal_loss([z[batch] for z in z_specific_adjs], [z[batch] for z in z_aug_adjs], z_fused_adj[batch]) * weight
        else:
            loss = model.cal_loss(z_specific_adjs, z_aug_adjs, z_fused_adj)

        loss.backward()
        optimizer.step()

        return loss

    def train(self, args):
        print(args)
        device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
        dm = RestingDataModule(processed_dir=args.processed_dir, batch_size=args.batch_size)
        dm.setup()
        train_loader = dm.train_dataloader()
        val_loader = dm.val_dataloader()
        test_loader = dm.test_dataloader()

        # --------------------------
        # 2) 初始化 learners / model
        #    我们假设每 trial 有 N channels；先用第一个样本读取形状决定维度
        # --------------------------
        sample0 = dm.trainset[0]
        # sample0['data'] is timeseries (T, C)
        ts0 = sample0['data']
        if ts0.dim() == 2:
            T, C = ts0.shape
        else:
            raise RuntimeError("Unexpected sample['data'] shape")

        # 简单 node feature extractor: mean/std per channel -> node features shape [C, 2]
        node_feat_dim = 2

        num_views = 2  # A_intra, A_global
        specific_graph_learner = [
            ATT_learner(2, node_feat_dim, args.k, 6, args.dropedge_rate, args.sparse, args.activation_learner) for _ in
            range(num_views)]
        fused_graph_learner = ATT_learner(2, node_feat_dim * (num_views + 1), args.k, 6, args.dropedge_rate,
                                          args.sparse, args.activation_learner)

        model = GCL(nlayers=args.nlayers, in_dim=node_feat_dim, hidden_dim=args.hidden_dim,
                    emb_dim=args.rep_dim, proj_dim=args.proj_dim,
                    dropout=args.dropout, sparse=args.sparse, num_g=num_views)

        # 优化器：一起优化 learners + fused + model
        opt_params = []
        for i in range(num_views):
            opt_params.append({'params': specific_graph_learner[i].parameters()})
        opt_params.append({'params': fused_graph_learner.parameters()})
        opt_params.append({'params': model.parameters()})

        if args.augment_type == 'generative':
            discriminator = Discriminator(node_feat_dim, args.hidden_dim, args.rep_dim, args.aug_lambda, args.dropout,
                                          args.dropedge_rate)
            optimizer_discriminator = torch.optim.Adam(discriminator.parameters(), lr=args.lr_dis,
                                                       weight_decay=args.w_decay)
        else:
            discriminator = None
            optimizer_discriminator = None

        optimizer = torch.optim.Adam(opt_params, lr=args.lr, weight_decay=args.w_decay)

        # move to device
        model.to(device)
        fused_graph_learner.to(device)
        specific_graph_learner = [m.to(device) for m in specific_graph_learner]
        if discriminator is not None:
            discriminator.to(device)

        # training bookkeeping
        for epoch in range(1, args.epochs + 1):
            model.train()
            [l.train() for l in specific_graph_learner]
            fused_graph_learner.train()
            if discriminator is not None:
                discriminator.eval()
            self.training = True

            epoch_loss_accum = 0.0
            n_batches = 0

            for batch in train_loader:
                # batch is dictionary; with batch_size=1 collate -> tensors possibly with extra dim
                # get raw timeseries and adjacency (if dataset returns precomputed A's)
                ts = batch['data']  # shape [T, C] or [B, T, C]
                label = batch['labels']  # scalar tensor or [B]
                sid = batch.get('id', None)

                # unify shapes: support batch_size=1 easiest
                if ts.dim() == 3:  # [B, T, C]
                    ts = ts[0]
                    label = label[0]

                ts = ts.to(device).float()  # [T, C]
                label = label.to(device).long()  # scalar

                # --- 构造节点特征 X: 这里用 mean/std （替换为 NodeFeatureExtractor 也行） ---
                X = torch.stack((ts.mean(dim=0), ts.std(dim=0)), dim=1).to(device)  # [C, 2]

                # --- 获得视图邻接：如果 RestingDataset 已经返回预计算的 A_intra / A_global，就直接用；
                #     否则可以使用你的 build_intra_region_view_mi / build_global_view（建议预计算）
                if 'A_intra' in batch and 'A_global' in batch:
                    A_intra = batch['A_intra']
                    A_global = batch['A_global']
                    if A_intra.dim() == 3: A_intra = A_intra[0]
                    if A_global.dim() == 3: A_global = A_global[0]
                    A_intra = A_intra.to(device).float()
                    A_global = A_global.to(device).float()
                else:
                    # fallback (slow): 需要确保region_map/global_edges已加载
                    if 'region_map' not in globals() or 'global_edges' not in globals():
                        print("Warning: region_map or global_edges not available, using identity matrices")
                        A_intra = torch.eye(X.shape[0]).to(device)
                        A_global = torch.eye(X.shape[0]).to(device)
                    else:
                        A_intra_np, _, _ = build_intra_region_view_mi(ts.cpu().numpy(), region_map, global_edges)
                        A_global_np, _, _ = build_global_view(ts.cpu().numpy(), w1=0.5, w2=0.5, fs=getattr(args, 'fs', 1.0))
                        A_intra = torch.from_numpy(A_intra_np).float().to(device)
                        A_global = torch.from_numpy(A_global_np).float().to(device)

                adjs = [A_intra, A_global]

                # --- 构造 view_features（复用原 AGG）：返回 list len=num_views, each [N, d]
                view_features = AGG([X for _ in range(len(adjs))], adjs, args.r, sparse=args.sparse)
                view_features.append(X)  # 原 pipeline 会把原始 features 也 appended

                # --- 现在我们可以复用现有的 loss_gcl 来做一次前向、loss 计算与 step ---
                loss = self.loss_gcl(model, specific_graph_learner, fused_graph_learner, X, view_features, adjs,
                                     optimizer, discriminator)

                epoch_loss_accum += loss.item()
                n_batches += 1

            avg_epoch_loss = epoch_loss_accum / max(1, n_batches)
            print(f"Epoch {epoch:03d} | avg CL loss {avg_epoch_loss:.4f}")

            # (可选) discriminator update step as in original code
            if discriminator is not None:
                # train discriminator per epoch: reuse original flow if needed.
                pass

            # eval / save learned fused graph for a few samples if desired
            if epoch % args.eval_freq == 0:
                # 运行一次 validation：取 val_loader 的若干样本做前向得到 learned_fused_adj 并保存或做 downstream eval
                model.eval();
                [l.eval() for l in specific_graph_learner];
                fused_graph_learner.eval()
                # example: compute fused adjacency for first val sample
                with torch.no_grad():
                    val_sample = next(iter(val_loader))
                    v_ts = val_sample['data']
                    if v_ts.dim() == 3: v_ts = v_ts[0]
                    v_ts = v_ts.to(device).float()
                    v_X = torch.stack((v_ts.mean(dim=0), v_ts.std(dim=0)), dim=1).to(device)
                    # get A_intra/A_global same way as above...
                    # compute view_features...
                    fused_embedding = fused_graph_learner(torch.cat(view_features, dim=1))
                    learned_fused_adj = fused_graph_learner.graph_process(fused_embedding)
                    # save learned_fused_adj.cpu().numpy() for inspection

        # training done
        self.training = False

    def print_results(self, validation_accu, test_accu, test_maf1, test_mif1):
        s_val = "Val accuracy: {:.4f} +/- {:.4f}".format(np.mean(validation_accu), np.std(validation_accu))
        s_test = "Test accuracy: {:.4f} +/- {:.4f}".format(np.mean(test_accu),np.std(test_accu))
        maf1_test = "Test maf1: {:.4f} +/- {:.4f}".format(np.mean(test_maf1),np.std(test_maf1))
        mif1_test = "Test mif1: {:.4f} +/- {:.4f}".format(np.mean(test_mif1),np.std(test_mif1))
        print(s_val)
        print(s_test)
        print(maf1_test)
        print(mif1_test)

        fh = open("result_" + args.dataset + "_Class.txt", "a")
        fh.write("Test maf1: {:.4f} +/- {:.4f}".format(np.mean(test_maf1),np.std(test_maf1)))
        fh.write('\r\n')
        fh.write("Test mif1: {:.4f} +/- {:.4f}".format(np.mean(test_mif1),np.std(test_mif1)))
        fh.write('\r\n')
        fh.flush()
        fh.close()


if __name__ == '__main__':

        experiment = Experiment()
        experiment.train(args)