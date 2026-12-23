/*
 * Common transport adapter bridging `mpc_transport_t` onto the TCP / TLS
 * full-mesh layer (`net_ctx_t` in `src/net/`).
 */

#include <string.h>

#include "mpc/mpc.h"

static int net_adapter_exchange_cb(
    void *impl, size_t round_idx, size_t self_idx, size_t n,
    const uint8_t *send_mask, const uint8_t *const *send_bufs,
    const size_t *send_lens, const uint8_t *recv_mask,
    const uint8_t **recv_bufs_out, size_t *recv_lens_out,
    uint64_t *bytes_sent_out, uint64_t *bytes_recv_out)
{
    mpc_net_adapter_t *ad = (mpc_net_adapter_t *)impl;
    net_round_tag_t tag;
    net_round_stats_t st;
    const uint8_t *local_rx_bufs[NET_MAX_PEERS];
    size_t local_rx_lens[NET_MAX_PEERS];
    const uint8_t **rx_b =
        (recv_bufs_out != NULL) ? recv_bufs_out : local_rx_bufs;
    size_t *rx_l = (recv_lens_out != NULL) ? recv_lens_out : local_rx_lens;

    if (ad == NULL || ad->net == NULL || ad->net->n != n ||
        ad->net->self_idx != self_idx) {
        return MPC_ABORT;
    }

    tag.session_id = ad->session_id;
    tag.attempt_id =
        ad->attempt_id + (uint32_t)((round_idx >> 16U) & 0xFFFFFFFFU);
    tag.round_id = (uint16_t)((round_idx & 0xFFFFU) + 1U);

    memset(&st, 0, sizeof(st));
    if (net_round_exchange(ad->net, &tag, send_mask, send_bufs, send_lens,
                           recv_mask, rx_b, rx_l, &st) != 0) {
        return MPC_ABORT;
    }

    *bytes_sent_out = st.payload_bytes_sent;
    *bytes_recv_out = st.payload_bytes_recv;
    return MPC_OK;
}

int mpc_net_adapter_init(mpc_net_adapter_t *adapter, net_ctx_t *net,
                         uint64_t session_id, uint32_t attempt_id)
{
    if (adapter == NULL || net == NULL) {
        return MPC_ABORT;
    }
    adapter->net = net;
    adapter->session_id = session_id;
    adapter->attempt_id = attempt_id;
    adapter->transport.impl = adapter;
    adapter->transport.exchange = net_adapter_exchange_cb;
    return MPC_OK;
}
