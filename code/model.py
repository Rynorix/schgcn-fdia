import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool


class PaperAttention(nn.Module):
    def __init__(self, inputs, outputs, heads=1, context_dim=4, dropout=.1, use_attention=True):
        super().__init__()
        self.outputs, self.heads, self.dropout = outputs, heads, dropout
        self.use_attention = use_attention
        self.lin = nn.Linear(inputs, outputs * heads, bias=False)
        self.att = nn.Parameter(torch.empty(heads, 2 * outputs + context_dim)) if use_attention else None
        self.bias = nn.Parameter(torch.zeros(outputs * heads))
        nn.init.xavier_uniform_(self.lin.weight)
        if self.att is not None:
            nn.init.xavier_uniform_(self.att)
        self.audit = False

    def forward(self, x, index, q):
        v, e = index
        n, edges = len(x), len(q)
        degree = torch.bincount(v, minlength=n).to(x.dtype).clamp_min(1)
        cardinality = torch.bincount(e, minlength=edges).to(x.dtype).clamp_min(1)
        wh = self.lin(x).view(n, self.heads, self.outputs)
        # Paper m_e = |e|^-1 sum_{u in e} d(u)^-1 W h_u.
        message = x.new_zeros((edges, self.heads, self.outputs))
        message.index_add_(0, e, wh[v] / degree[v, None, None])
        message = message / cardinality[:, None, None]
        if self.att is None:
            alpha = degree[v, None].reciprocal().expand(-1, self.heads)
        else:
            # Applying the attention vector to the concatenation in Eq. (10)
            # is equivalent to three dot products without copying the features per incidence.
            node_weights, edge_weights, context_weights = self.att.split(
                (self.outputs, self.outputs, q.shape[1]), dim=1
            )
            node_scores = (wh * node_weights).sum(-1)
            edge_scores = (message * edge_weights).sum(-1) + q @ context_weights.T
            logits = F.leaky_relu(node_scores[v] + edge_scores[e], negative_slope=.2)
            # Group by the target bus to normalize over its incident hyperedges.
            alpha = softmax(logits, v, num_nodes=n)
        if self.audit:
            self.last_alpha = alpha.detach()
            self.last_messages = message.detach()
        alpha = F.dropout(alpha, self.dropout, training=self.training)
        out = x.new_zeros((n, self.heads, self.outputs))
        out.index_add_(0, v, alpha[..., None] * message[e])
        return out.flatten(1) + self.bias


class SCHGCN(nn.Module):
    def __init__(self, context, hidden=64, dropout=.05, gamma=.5):
        super().__init__()
        self.dropout, self.gamma = dropout, gamma
        self.register_buffer('revision_context', torch.as_tensor(context, dtype=torch.float32))
        self.conv1 = PaperAttention(4, hidden, heads=8, dropout=0.0)
        self.conv2 = PaperAttention(hidden * 8, hidden, dropout=0.0)
        self.conv3 = PaperAttention(hidden, hidden, dropout=0.0)
        self.context_projection = nn.Linear(10, 4)
        self.res_proj1 = nn.Linear(hidden * 8, hidden)
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(hidden * 8), nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.global_att = nn.Linear(hidden, 1, bias=False)
        self.fc1, self.fc2 = nn.Linear(hidden * 3, hidden), nn.Linear(hidden, 2)
        # Equal-width context/state encoders prevent 512 raw state coordinates
        # from numerically dominating the 10 context coordinates at fusion.
        self.social_encoder = nn.Sequential(nn.Linear(10, 8), nn.ELU())
        self.state2 = nn.Sequential(nn.Linear(hidden * 8, 8), nn.ELU())
        self.state3 = nn.Sequential(nn.Linear(hidden, 8), nn.ELU())
        self.refine2 = nn.Sequential(nn.Linear(16, 16), nn.ELU(), nn.Linear(16, 4))
        self.refine3 = nn.Sequential(nn.Linear(16, 16), nn.ELU(), nn.Linear(16, 4))
        for layer in [self.refine2[-1], self.refine3[-1]]:
            nn.init.normal_(layer.weight, std=1e-3)
            nn.init.zeros_(layer.bias)

        self.pool_norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(3))
        self.electrical_encoder = nn.Sequential(
            nn.Linear(4, 32), nn.LeakyReLU(0.01), nn.Linear(32, 4)
        )

    def refine(self, a, social, h, index, state_encoder, fusion):
        v, e = index
        count = torch.bincount(e, minlength=len(a)).to(h.dtype)
        pooled = h.new_zeros((len(a), h.shape[-1]))
        pooled.index_add_(0, e, h[v])
        state = state_encoder(pooled / count.clamp_min(1)[:, None])
        correction = fusion(torch.cat([state, torch.tanh(social) * state], 1))
        return .5 + self.gamma * ((a + correction).sigmoid() - .5)

    def forward(self, x, index, batch, hyperedge_attr):
        a = self.context_projection(hyperedge_attr)
        social = self.social_encoder(hyperedge_attr)
        q = .5 + self.gamma * (a.sigmoid() - .5)
        x = x + self.electrical_encoder(x)
        h = self.ln1(F.elu(self.conv1(x, index, q)))
        h = F.dropout(h, self.dropout, self.training)
        q = self.refine(a, social, h, index, self.state2, self.refine2)
        h = self.ln2(F.elu(self.conv2(h, index, q)) + self.res_proj1(h))
        h = F.dropout(h, self.dropout, self.training)
        q = self.refine(a, social, h, index, self.state3, self.refine3)
        h = self.ln3(F.elu(self.conv3(h, index, q)) + h)
        branches = (global_mean_pool(h, batch), global_max_pool(h, batch),
                    global_add_pool(self.global_att(h).sigmoid() * h, batch))
        z = torch.cat([norm(b) for norm, b in zip(self.pool_norms, branches)], 1)
        return self.fc2(F.dropout(F.relu(self.fc1(z)), self.dropout, self.training))
