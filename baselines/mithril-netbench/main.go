package main

import (
	"bufio"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/cloudflare/circl/sign/thmldsa/thmldsa44"
	"github.com/cloudflare/circl/sign/thmldsa/thmldsa65"
	"github.com/cloudflare/circl/sign/thmldsa/thmldsa87"
	"golang.org/x/sys/unix"
)

const (
	msgBarrier byte = 0
	msgR1      byte = 1
	msgR2      byte = 2
	msgR3      byte = 3

	frameHdrLen = 13 // 4B len + 1B type + 4B sigIdx + 4B attempt
	// Each frame header is followed by the sender's CLOCK_MONOTONIC send
	// time for the link emulation; it is not counted in the wire bytes.
	stampLen = 8
)

type peerConf struct {
	id   int
	addr string
}

type rxFrame struct {
	from    int
	mtype   byte
	sigIdx  uint32
	attempt uint32
	payload []byte
}

type peerConn struct {
	id   int
	conn net.Conn
	wmu  sync.Mutex
	bw   *bufio.Writer
}

type mesh struct {
	selfID  int
	peers   map[int]*peerConn
	peerIDs []int
	links   map[int]*wanLink
	emuOn   bool
	egress  *egressQueue
	ingress *ingressQueue

	mu     sync.Mutex
	cond   *sync.Cond
	inbox  map[uint64]map[int][]byte // key=(sig<<24 | attempt<<8 | type) -> from -> payload
	closed bool
}

func frameKey(sigIdx, attempt uint32, mtype byte) uint64 {
	return (uint64(sigIdx) << 32) | (uint64(attempt) << 8) | uint64(mtype)
}

func loadPeers(path string) ([]peerConf, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []peerConf
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) != 3 {
			return nil, fmt.Errorf("invalid peer line: %q", line)
		}
		id, err := strconv.Atoi(fields[0])
		if err != nil {
			return nil, err
		}
		out = append(out, peerConf{id: id, addr: net.JoinHostPort(fields[1], fields[2])})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].id < out[j].id })
	return out, nil
}

func setTCPNoDelay(c net.Conn) {
	if tc, ok := c.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
		_ = tc.SetReadBuffer(4 * 1024 * 1024)
		_ = tc.SetWriteBuffer(4 * 1024 * 1024)
	}
}

func initMesh(selfID int, confs []peerConf, lc linkConfig) (*mesh, error) {
	var selfAddr string
	for _, c := range confs {
		if c.id == selfID {
			selfAddr = c.addr
			break
		}
	}
	if selfAddr == "" {
		return nil, fmt.Errorf("selfID %d not in config", selfID)
	}

	m := &mesh{
		selfID: selfID,
		peers:  make(map[int]*peerConn, len(confs)-1),
		links:  make(map[int]*wanLink, len(confs)-1),
		emuOn:  lc.on(),
		inbox:  make(map[uint64]map[int][]byte),
	}
	m.cond = sync.NewCond(&m.mu)
	if m.emuOn && lc.bwModel != "link" {
		m.egress = &egressQueue{bps: lc.bwMbps * 1e6}
		m.ingress = &ingressQueue{bps: lc.bwMbps * 1e6}
	}

	needIn := 0
	var outPeers []peerConf
	for _, c := range confs {
		if c.id == selfID {
			continue
		}
		m.peerIDs = append(m.peerIDs, c.id)
		m.links[c.id] = lc.link(c.id, selfID)
		if c.id < selfID {
			needIn++
		} else {
			outPeers = append(outPeers, c)
		}
	}

	var ln net.Listener
	var err error
	if needIn > 0 {
		ln, err = net.Listen("tcp", selfAddr)
		if err != nil {
			return nil, fmt.Errorf("listen %s: %w", selfAddr, err)
		}
		defer ln.Close()
	}

	var connMu sync.Mutex
	var wg sync.WaitGroup
	errCh := make(chan error, len(confs))

	// Accept connections from lower-ID peers
	if needIn > 0 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < needIn; i++ {
				c, err := ln.Accept()
				if err != nil {
					errCh <- fmt.Errorf("accept: %w", err)
					return
				}
				setTCPNoDelay(c)
				var hdr [4]byte
				if _, err := io.ReadFull(c, hdr[:]); err != nil {
					_ = c.Close()
					errCh <- fmt.Errorf("read hello: %w", err)
					return
				}
				rid := int(binary.LittleEndian.Uint32(hdr[:]))
				connMu.Lock()
				m.peers[rid] = &peerConn{id: rid, conn: c, bw: bufio.NewWriterSize(c, 256*1024)}
				connMu.Unlock()
			}
		}()
	}

	// Dial higher-ID peers
	for _, p := range outPeers {
		wg.Add(1)
		go func(pc peerConf) {
			defer wg.Done()
			deadline := time.Now().Add(30 * time.Second)
			for {
				c, err := net.DialTimeout("tcp", pc.addr, 2*time.Second)
				if err == nil {
					setTCPNoDelay(c)
					var hdr [4]byte
					binary.LittleEndian.PutUint32(hdr[:], uint32(selfID))
					if _, err := c.Write(hdr[:]); err != nil {
						_ = c.Close()
						errCh <- fmt.Errorf("write hello to %d: %w", pc.id, err)
						return
					}
					connMu.Lock()
					m.peers[pc.id] = &peerConn{id: pc.id, conn: c, bw: bufio.NewWriterSize(c, 256*1024)}
					connMu.Unlock()
					return
				}
				if time.Now().After(deadline) {
					errCh <- fmt.Errorf("dial peer %d (%s): %w", pc.id, pc.addr, err)
					return
				}
				time.Sleep(15 * time.Millisecond)
			}
		}(p)
	}

	wg.Wait()
	select {
	case e := <-errCh:
		return nil, e
	default:
	}

	// Start one reader goroutine per peer (parallel across peers, FIFO per peer)
	for _, pid := range m.peerIDs {
		pc := m.peers[pid]
		go m.readLoop(pc)
	}
	return m, nil
}

func (m *mesh) readLoop(pc *peerConn) {
	br := bufio.NewReaderSize(pc.conn, 256*1024)
	var hdr [frameHdrLen + stampLen]byte
	link := m.links[pc.id]
	for {
		if _, err := io.ReadFull(br, hdr[:]); err != nil {
			m.mu.Lock()
			m.closed = true
			m.cond.Broadcast()
			m.mu.Unlock()
			return
		}
		plen := binary.LittleEndian.Uint32(hdr[0:4])
		mtype := hdr[4]
		sigIdx := binary.LittleEndian.Uint32(hdr[5:9])
		attempt := binary.LittleEndian.Uint32(hdr[9:13])
		buf := make([]byte, plen)
		if plen > 0 {
			if _, err := io.ReadFull(br, buf); err != nil {
				m.mu.Lock()
				m.closed = true
				m.cond.Broadcast()
				m.mu.Unlock()
				return
			}
		}
		if m.emuOn && mtype != msgBarrier {
			tSend := int64(binary.LittleEndian.Uint64(hdr[frameHdrLen:]))
			ready := link.deliverAt(tSend, int(plen)+frameHdrLen)
			if m.ingress != nil {
				m.ingress.wait(m.ingress.add(ready, pc.id, int(plen)+frameHdrLen), nil)
			} else if wait := time.Duration(ready - monoNs()); wait > 0 {
				time.Sleep(wait)
			}
		}
		k := frameKey(sigIdx, attempt, mtype)
		m.mu.Lock()
		slot := m.inbox[k]
		if slot == nil {
			slot = make(map[int][]byte, len(m.peerIDs))
			m.inbox[k] = slot
		}
		slot[pc.id] = buf
		m.cond.Broadcast()
		m.mu.Unlock()
	}
}

func (m *mesh) close() {
	for _, pc := range m.peers {
		_ = pc.conn.Close()
	}
}

// broadcastAndCollect sends payload to all peers in parallel and waits until
// all peers' frames for (sigIdx, attempt, mtype) have arrived.
// Returns (ordered [][]byte for 0..T-1, payloadBytesSent, wireBytesSent, error).
func (m *mesh) broadcastAndCollect(totalParties int, sigIdx, attempt uint32, mtype byte, mine []byte) ([][]byte, uint64, uint64, error) {
	var hdr [frameHdrLen + stampLen]byte
	binary.LittleEndian.PutUint32(hdr[0:4], uint32(len(mine)))
	hdr[4] = mtype
	binary.LittleEndian.PutUint32(hdr[5:9], sigIdx)
	binary.LittleEndian.PutUint32(hdr[9:13], attempt)

	// Stamps: the send time, or with the NIC model the egress departure
	// time, frames entering the egress queue in the order self + 1,
	// self + 2, ... (mod T). Barriers bypass the emulation.
	t0 := monoNs()
	stamps := make(map[int]int64, len(m.peerIDs))
	for k := 1; k < totalParties; k++ {
		pid := (m.selfID + k) % totalParties
		if _, ok := m.peers[pid]; !ok {
			continue
		}
		stamps[pid] = t0
		if mtype != msgBarrier {
			stamps[pid] = m.egress.depart(t0, len(mine)+frameHdrLen)
		}
	}
	var wg sync.WaitGroup
	errCh := make(chan error, len(m.peerIDs))
	for _, pid := range m.peerIDs {
		pc := m.peers[pid]
		wg.Add(1)
		go func(pc *peerConn, stamp int64) {
			defer wg.Done()
			pc.wmu.Lock()
			h := hdr
			binary.LittleEndian.PutUint64(h[frameHdrLen:], uint64(stamp))
			_, err := pc.bw.Write(h[:])
			if err == nil && len(mine) > 0 {
				_, err = pc.bw.Write(mine)
			}
			if err == nil {
				err = pc.bw.Flush()
			}
			pc.wmu.Unlock()
			if err != nil {
				errCh <- err
			}
		}(pc, stamps[pid])
	}
	wg.Wait()
	select {
	case err := <-errCh:
		return nil, 0, 0, err
	default:
	}

	k := frameKey(sigIdx, attempt, mtype)
	need := len(m.peerIDs)
	m.mu.Lock()
	for {
		slot := m.inbox[k]
		if slot != nil && len(slot) >= need {
			out := make([][]byte, totalParties)
			out[m.selfID] = mine
			for pid, b := range slot {
				out[pid] = b
			}
			delete(m.inbox, k)
			m.mu.Unlock()
			pBytes := uint64(len(mine)) * uint64(need)
			wBytes := uint64(len(mine)+frameHdrLen) * uint64(need)
			return out, pBytes, wBytes, nil
		}
		if m.closed {
			m.mu.Unlock()
			return nil, 0, 0, fmt.Errorf("peer connection closed while waiting for type=%d sig=%d att=%d", mtype, sigIdx, attempt)
		}
		m.cond.Wait()
	}
}

func (m *mesh) barrier(totalParties int, id uint32) error {
	_, _, _, err := m.broadcastAndCollect(totalParties, id, 0, msgBarrier, nil)
	return err
}

func processCPUNs() int64 {
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		return 0
	}
	return (ru.Utime.Sec+ru.Stime.Sec)*1e9 + (ru.Utime.Usec+ru.Stime.Usec)*1e3
}

type signerOps interface {
	KVal() int
	SigSize() int
	Round1() ([]byte, any, error)
	Round2(act uint8, msg, ctx []byte, msgs1 [][]byte, st1 any) ([]byte, any, error)
	Round3(msgs2 [][]byte, st2 any) ([]byte, error)
	CombineAndVerify(msg, ctx []byte, msgs2, msgs3 [][]byte) (bool, bool)
}

type ops44 struct {
	params *thmldsa44.ThresholdParams
	pk     *thmldsa44.PublicKey
	sk     *thmldsa44.PrivateKey
}

func newOps44(t, n, selfID int, seed *[32]byte) (*ops44, error) {
	p, err := thmldsa44.GetThresholdParams(uint8(t), uint8(n))
	if err != nil {
		return nil, err
	}
	pk, sks := thmldsa44.NewThresholdKeysFromSeed(seed, p)
	sk := sks[selfID]
	return &ops44{params: p, pk: pk, sk: &sk}, nil
}
func (o *ops44) KVal() int    { return int(o.params.K) }
func (o *ops44) SigSize() int { return thmldsa44.SignatureSize }
func (o *ops44) Round1() ([]byte, any, error) {
	m, st, err := thmldsa44.Round1(o.sk, o.params)
	return m, &st, err
}
func (o *ops44) Round2(act uint8, msg, ctx []byte, msgs1 [][]byte, st1 any) ([]byte, any, error) {
	m, st, err := thmldsa44.Round2(o.sk, act, msg, ctx, msgs1, st1.(*thmldsa44.StRound1), o.params)
	return m, &st, err
}
func (o *ops44) Round3(msgs2 [][]byte, st2 any) ([]byte, error) {
	return thmldsa44.Round3(o.sk, msgs2, st2.(*thmldsa44.StRound2), o.params)
}
func (o *ops44) CombineAndVerify(msg, ctx []byte, msgs2, msgs3 [][]byte) (bool, bool) {
	var sig [thmldsa44.SignatureSize]byte
	if !thmldsa44.Combine(o.pk, msg, ctx, msgs2, msgs3, sig[:], o.params) {
		return false, false
	}
	return true, thmldsa44.Verify(o.pk, msg, ctx, sig[:])
}

type ops65 struct {
	params *thmldsa65.ThresholdParams
	pk     *thmldsa65.PublicKey
	sk     *thmldsa65.PrivateKey
}

func newOps65(t, n, selfID int, seed *[32]byte) (*ops65, error) {
	p, err := thmldsa65.GetThresholdParams(uint8(t), uint8(n))
	if err != nil {
		return nil, err
	}
	pk, sks := thmldsa65.NewThresholdKeysFromSeed(seed, p)
	sk := sks[selfID]
	return &ops65{params: p, pk: pk, sk: &sk}, nil
}
func (o *ops65) KVal() int    { return int(o.params.K) }
func (o *ops65) SigSize() int { return thmldsa65.SignatureSize }
func (o *ops65) Round1() ([]byte, any, error) {
	m, st, err := thmldsa65.Round1(o.sk, o.params)
	return m, &st, err
}
func (o *ops65) Round2(act uint8, msg, ctx []byte, msgs1 [][]byte, st1 any) ([]byte, any, error) {
	m, st, err := thmldsa65.Round2(o.sk, act, msg, ctx, msgs1, st1.(*thmldsa65.StRound1), o.params)
	return m, &st, err
}
func (o *ops65) Round3(msgs2 [][]byte, st2 any) ([]byte, error) {
	return thmldsa65.Round3(o.sk, msgs2, st2.(*thmldsa65.StRound2), o.params)
}
func (o *ops65) CombineAndVerify(msg, ctx []byte, msgs2, msgs3 [][]byte) (bool, bool) {
	var sig [thmldsa65.SignatureSize]byte
	if !thmldsa65.Combine(o.pk, msg, ctx, msgs2, msgs3, sig[:], o.params) {
		return false, false
	}
	return true, thmldsa65.Verify(o.pk, msg, ctx, sig[:])
}

type ops87 struct {
	params *thmldsa87.ThresholdParams
	pk     *thmldsa87.PublicKey
	sk     *thmldsa87.PrivateKey
}

func newOps87(t, n, selfID int, seed *[32]byte) (*ops87, error) {
	p, err := thmldsa87.GetThresholdParams(uint8(t), uint8(n))
	if err != nil {
		return nil, err
	}
	pk, sks := thmldsa87.NewThresholdKeysFromSeed(seed, p)
	sk := sks[selfID]
	return &ops87{params: p, pk: pk, sk: &sk}, nil
}
func (o *ops87) KVal() int    { return int(o.params.K) }
func (o *ops87) SigSize() int { return thmldsa87.SignatureSize }
func (o *ops87) Round1() ([]byte, any, error) {
	m, st, err := thmldsa87.Round1(o.sk, o.params)
	return m, &st, err
}
func (o *ops87) Round2(act uint8, msg, ctx []byte, msgs1 [][]byte, st1 any) ([]byte, any, error) {
	m, st, err := thmldsa87.Round2(o.sk, act, msg, ctx, msgs1, st1.(*thmldsa87.StRound1), o.params)
	return m, &st, err
}
func (o *ops87) Round3(msgs2 [][]byte, st2 any) ([]byte, error) {
	return thmldsa87.Round3(o.sk, msgs2, st2.(*thmldsa87.StRound2), o.params)
}
func (o *ops87) CombineAndVerify(msg, ctx []byte, msgs2, msgs3 [][]byte) (bool, bool) {
	var sig [thmldsa87.SignatureSize]byte
	if !thmldsa87.Combine(o.pk, msg, ctx, msgs2, msgs3, sig[:], o.params) {
		return false, false
	}
	return true, thmldsa87.Verify(o.pk, msg, ctx, sig[:])
}

func main() {
	paramSet := flag.Int("param", 44, "ML-DSA parameter set (44, 65, 87)")
	nTotal := flag.Int("n-star", 3, "Total key-holding parties n* (N in Mithril, <= 6)")
	nActive := flag.Int("n", 2, "Active signing threshold n (T in Mithril, 2 <= n <= n*)")
	selfID := flag.Int("id", 0, "0-indexed active signer ID (0 .. n-1)")
	cfgPath := flag.String("config", "", "Peers config file (<id> <host> <port>)")
	delayMs := flag.Int("delay-ms", 0, "User-space one-way receive delay in ms")
	wanMatrix := flag.String("wan-matrix", "", "Emulated WAN: region round-trip-time matrix (party id i in region i mod R, one-way delay = RTT/2)")
	bwMbps := flag.Float64("bandwidth", 0, "Emulated bandwidth in Mbit/s (0: unlimited)")
	bwModel := flag.String("bw-model", "nic", "Bandwidth model: nic (one interface per party) or link (per directed link)")
	jitterMs := flag.Float64("jitter", 0, "Emulated per-frame delay jitter std. dev. in ms")
	jitterFrac := flag.Float64("jitter-frac", 0, "Emulated jitter std. dev. as a fraction of each link's one-way delay")
	jitterSeed := flag.Uint64("seed", 0x5EED, "Seed of the per-link jitter generators")
	repeats := flag.Int("repeats", 5, "Number of signatures to produce")
	evalCSV := flag.String("eval-csv", "", "Output CSV path")
	flag.Parse()

	confs, err := loadPeers(*cfgPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "netbench[%d]: loadPeers: %v\n", *selfID, err)
		os.Exit(1)
	}
	if len(confs) != *nActive {
		fmt.Fprintf(os.Stderr, "netbench[%d]: expected %d peers in config, got %d\n", *selfID, *nActive, len(confs))
		os.Exit(1)
	}

	var seed [32]byte
	binary.LittleEndian.PutUint64(seed[:], uint64(*paramSet*1000+*nTotal*10+*nActive))

	var ops signerOps
	switch *paramSet {
	case 44:
		ops, err = newOps44(*nActive, *nTotal, *selfID, &seed)
	case 65:
		ops, err = newOps65(*nActive, *nTotal, *selfID, &seed)
	case 87:
		ops, err = newOps87(*nActive, *nTotal, *selfID, &seed)
	default:
		err = fmt.Errorf("unsupported param %d", *paramSet)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "netbench[%d]: init ops: %v\n", *selfID, err)
		os.Exit(1)
	}

	if *bwModel != "nic" && *bwModel != "link" {
		fmt.Fprintf(os.Stderr, "netbench[%d]: -bw-model must be nic or link\n", *selfID)
		os.Exit(1)
	}
	lc := linkConfig{uniform: time.Duration(*delayMs) * time.Millisecond, bwMbps: *bwMbps,
		bwModel: *bwModel, jitterMs: *jitterMs, jitterFrac: *jitterFrac, seed: *jitterSeed}
	if *wanMatrix != "" {
		if lc.rtt, err = loadRTTMatrix(*wanMatrix); err != nil {
			fmt.Fprintf(os.Stderr, "netbench[%d]: wan matrix: %v\n", *selfID, err)
			os.Exit(1)
		}
	}
	meanDelayMs := lc.meanDelayMs(*selfID, confs)
	m, err := initMesh(*selfID, confs, lc)
	if err != nil {
		fmt.Fprintf(os.Stderr, "netbench[%d]: initMesh: %v\n", *selfID, err)
		os.Exit(1)
	}
	defer m.close()

	var csvFile *os.File
	if *evalCSV != "" {
		csvFile, err = os.Create(*evalCSV)
		if err != nil {
			fmt.Fprintf(os.Stderr, "netbench[%d]: create csv: %v\n", *selfID, err)
			os.Exit(1)
		}
		defer csvFile.Close()
		fmt.Fprintln(csvFile, "param_set,n_star,n,k,delay_ms,party_id,sig_idx,attempts,rounds,wall_ms,cpu_ms,r1_bytes_sent,r2_bytes_sent,r3_bytes_sent,payload_bytes_sent,wire_bytes_sent,verified,req_t0_real_ns,req_t1_real_ns")
	}

	act := uint8((1 << *nActive) - 1)
	ctxBytes := make([]byte, 8)
	barrierSeq := uint32(0)

	for sigIdx := 0; sigIdx < *repeats; sigIdx++ {
		if err := m.barrier(*nActive, barrierSeq); err != nil {
			fmt.Fprintf(os.Stderr, "netbench[%d]: barrier: %v\n", *selfID, err)
			os.Exit(1)
		}
		barrierSeq++

		msg := []byte(fmt.Sprintf("mithril-bench-sig-%06d", sigIdx))
		var r1Bytes, r2Bytes, r3Bytes, wireBytes uint64
		attempts := 0
		verified := 0

		cpuStart := processCPUNs()
		wallStart := time.Now()

		for att := 0; att < 570; att++ {
			attempts++
			m1, st1, err := ops.Round1()
			if err != nil {
				fmt.Fprintf(os.Stderr, "netbench[%d]: Round1: %v\n", *selfID, err)
				os.Exit(1)
			}
			msgs1, p1, w1, err := m.broadcastAndCollect(*nActive, uint32(sigIdx), uint32(att), msgR1, m1)
			if err != nil {
				fmt.Fprintf(os.Stderr, "netbench[%d]: net R1: %v\n", *selfID, err)
				os.Exit(1)
			}
			r1Bytes += p1
			wireBytes += w1

			m2, st2, err := ops.Round2(act, msg, ctxBytes, msgs1, st1)
			if err != nil {
				fmt.Fprintf(os.Stderr, "netbench[%d]: Round2: %v\n", *selfID, err)
				os.Exit(1)
			}
			msgs2, p2, w2, err := m.broadcastAndCollect(*nActive, uint32(sigIdx), uint32(att), msgR2, m2)
			if err != nil {
				fmt.Fprintf(os.Stderr, "netbench[%d]: net R2: %v\n", *selfID, err)
				os.Exit(1)
			}
			r2Bytes += p2
			wireBytes += w2

			m3, err := ops.Round3(msgs2, st2)
			if err != nil {
				fmt.Fprintf(os.Stderr, "netbench[%d]: Round3: %v\n", *selfID, err)
				os.Exit(1)
			}
			msgs3, p3, w3, err := m.broadcastAndCollect(*nActive, uint32(sigIdx), uint32(att), msgR3, m3)
			if err != nil {
				fmt.Fprintf(os.Stderr, "netbench[%d]: net R3: %v\n", *selfID, err)
				os.Exit(1)
			}
			r3Bytes += p3
			wireBytes += w3

			ok, ver := ops.CombineAndVerify(msg, ctxBytes, msgs2, msgs3)
			if ok {
				if !ver {
					fmt.Fprintf(os.Stderr, "netbench[%d]: signature verify failed!\n", *selfID)
					os.Exit(1)
				}
				verified = 1
				break
			}
		}

		wallEnd := time.Now()
		wallMs := float64(wallEnd.Sub(wallStart).Nanoseconds()) / 1e6
		cpuMs := float64(processCPUNs()-cpuStart) / 1e6
		payloadBytes := r1Bytes + r2Bytes + r3Bytes

		if verified != 1 {
			fmt.Fprintf(os.Stderr, "netbench[%d]: failed to sign within 570 attempts\n", *selfID)
			os.Exit(1)
		}
		if csvFile != nil {
			fmt.Fprintf(csvFile, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%d,%d,%d,%d,%d,%d,%d,%d\n",
				*paramSet, *nTotal, *nActive, ops.KVal(), meanDelayMs, *selfID, sigIdx,
				attempts, attempts*3, wallMs, cpuMs, r1Bytes, r2Bytes, r3Bytes, payloadBytes, wireBytes, verified,
				wallStart.UnixNano(), wallEnd.UnixNano())
		}
	}

	_ = m.barrier(*nActive, barrierSeq)
}

// User-space emulation of wide-area links, applied to protocol round
// frames (barriers bypass it). Each directed link j -> i has a one-way
// delay d and a jitter standard deviation s; J ~ N(0, s^2) comes from a
// per-link PRNG seeded by the run seed and the link end points. Party id i
// sits in region i mod R of a round-trip-time matrix and each link gets
// half the round-trip time of its two regions. All parties run on one host
// and share CLOCK_MONOTONIC.
//
// Bandwidth model "nic" (default): see the interface model below.
// Bandwidth model "link": every directed link has its own bandwidth R; a
// frame of B wire bytes sent at t_send is delivered at
//
//	start      = max(t_send, busy_until)
//	busy_until = start + B * 8 / R
//	ready      = max(busy_until + max(0, d + J), last_ready)

type linkConfig struct {
	rtt        [][]float64
	uniform    time.Duration
	bwMbps     float64
	bwModel    string
	jitterMs   float64
	jitterFrac float64
	seed       uint64
}

func (c linkConfig) on() bool {
	return c.rtt != nil || c.uniform > 0 || c.bwMbps > 0 || c.jitterMs > 0 || c.jitterFrac > 0
}

func (c linkConfig) delayNs(from, to int) int64 {
	if c.rtt != nil {
		r := len(c.rtt)
		return int64(math.Round(c.rtt[from%r][to%r] * 5e5))
	}
	return c.uniform.Nanoseconds()
}

func (c linkConfig) meanDelayMs(self int, confs []peerConf) int {
	var sum int64
	cnt := int64(0)
	for _, pc := range confs {
		if pc.id != self {
			sum += c.delayNs(pc.id, self)
			cnt++
		}
	}
	if cnt == 0 {
		return 0
	}
	return int((sum/cnt + 500000) / 1000000)
}

func (c linkConfig) link(from, to int) *wanLink {
	l := &wanLink{delayNs: c.delayNs(from, to)}
	if c.bwModel == "link" {
		l.bwBps = c.bwMbps * 1e6
	}
	l.jitterNs = c.jitterMs*1e6 + c.jitterFrac*float64(l.delayNs)
	// Party ids are 0-based here; mix them as 1-based ids.
	mix := c.seed ^ (uint64(from+1)<<8|uint64(to+1))*0xD1B54A32D192ED03
	l.rngState = splitmix64(&mix)
	return l
}

type wanLink struct {
	mu        sync.Mutex
	delayNs   int64
	bwBps     float64
	jitterNs  float64
	busyUntil int64
	lastReady int64
	rngState  uint64
}

func monoNs() int64 {
	var ts unix.Timespec
	if err := unix.ClockGettime(unix.CLOCK_MONOTONIC, &ts); err != nil {
		return time.Now().UnixNano()
	}
	return ts.Nano()
}

func splitmix64(s *uint64) uint64 {
	*s += 0x9E3779B97F4A7C15
	z := *s
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func rngOpen01(s *uint64) float64 {
	return (float64(splitmix64(s)>>11) + 0.5) * (1.0 / 9007199254740992.0)
}

func (l *wanLink) deliverAt(tSend int64, wireBytes int) int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	start := tSend
	if l.busyUntil > start {
		start = l.busyUntil
	}
	done := start
	if l.bwBps > 0 {
		done += int64(math.Ceil(float64(wireBytes) * 8e9 / l.bwBps))
	}
	l.busyUntil = done
	prop := l.delayNs
	if l.jitterNs > 0 {
		u1 := rngOpen01(&l.rngState)
		u2 := rngOpen01(&l.rngState)
		z := math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
		d := float64(l.delayNs) + z*l.jitterNs
		if d <= 0 {
			prop = 0
		} else {
			prop = int64(math.Round(d))
		}
	}
	ready := done + prop
	if ready < l.lastReady {
		ready = l.lastReady
	}
	l.lastReady = ready
	return ready
}

// Per-party network interface (NIC) model, the default bandwidth model.
// Every party has one interface of rate R: the frames it sends share one
// egress queue and the frames it receives share one ingress queue, while
// links between interfaces only add their one-way delay and jitter. A
// frame of B wire bytes handed to the interface at t_send is delivered at
//
//	depart = max(t_send, egress_busy) + B * 8 / R      (egress_busy = depart)
//	arrive = max(depart + max(0, d + J), last_arrive_on_link)
//	ready  = max(arrive, ingress_busy + B * 8 / R)      (ingress_busy = ready)
//
// with frames served at the receiver in order of arrive (ties: lower
// sender id, then reception order). The sender computes depart and sends
// it as the frame's stamp. Within one broadcast the frames enter the
// egress queue in the order self + 1, self + 2, ... (mod n). With the
// per-link model ("link") every directed link has its own rate-R
// serialiser instead.

func serNs(wireBytes int, bps float64) int64 {
	if bps <= 0 {
		return 0
	}
	return int64(math.Ceil(float64(wireBytes) * 8e9 / bps))
}

type egressQueue struct {
	mu   sync.Mutex
	bps  float64
	busy int64
}

// depart returns the time the last bit of a frame handed over at t leaves
// the interface.
func (q *egressQueue) depart(t int64, wireBytes int) int64 {
	if q == nil || q.bps <= 0 {
		return t
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.busy > t {
		t = q.busy
	}
	q.busy = t + serNs(wireBytes, q.bps)
	return q.busy
}

type ingressFrame struct {
	arrive    int64
	from      int
	seq       uint64
	wireBytes int
	ready     int64
	committed bool
}

type ingressQueue struct {
	mu         sync.Mutex
	bps        float64
	busy       int64
	lastArrive int64
	seq        uint64
	late       uint64
	pend       []*ingressFrame
}

func (g *ingressQueue) add(arrive int64, from, wireBytes int) *ingressFrame {
	g.mu.Lock()
	defer g.mu.Unlock()
	f := &ingressFrame{arrive: arrive, from: from, seq: g.seq, wireBytes: wireBytes, ready: arrive}
	g.seq++
	if arrive < g.lastArrive {
		g.late++
	}
	pos := len(g.pend)
	g.pend = append(g.pend, nil)
	for pos > 0 {
		h := g.pend[pos-1]
		if h.arrive < f.arrive || (h.arrive == f.arrive && (h.from < f.from || (h.from == f.from && h.seq < f.seq))) {
			break
		}
		g.pend[pos] = h
		pos--
	}
	g.pend[pos] = f
	return f
}

// advance serves the queue up to now: pending frames get provisional
// delivery times and the head frames due by now are committed.
func (g *ingressQueue) advance(now int64) {
	busy := g.busy
	n := 0
	committing := true
	for _, f := range g.pend {
		done := busy + serNs(f.wireBytes, g.bps)
		if f.arrive > done {
			done = f.arrive
		}
		busy = done
		f.ready = done
		if committing && done <= now {
			f.committed = true
			g.busy = done
			g.lastArrive = f.arrive
			n++
		} else {
			committing = false
		}
	}
	if n > 0 {
		g.pend = append(g.pend[:0], g.pend[n:]...)
	}
}

// wait blocks until frame f has been received by the interface; it
// returns false if done is closed first.
func (g *ingressQueue) wait(f *ingressFrame, done <-chan struct{}) bool {
	for {
		g.mu.Lock()
		now := monoNs()
		g.advance(now)
		if f.committed {
			g.mu.Unlock()
			return true
		}
		w := time.Duration(f.ready - now)
		g.mu.Unlock()
		if w < 50*time.Microsecond {
			w = 50 * time.Microsecond
		}
		timer := time.NewTimer(w)
		select {
		case <-timer.C:
		case <-done:
			timer.Stop()
			return false
		}
	}
}

// loadRTTMatrix parses "region,<names>" followed by one row per region
// ("<name>,<rtt_1>,...,<rtt_R>" in ms); '#' starts a comment.
func loadRTTMatrix(path string) ([][]float64, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var names []string
	var rows [][]float64
	for _, line := range strings.Split(string(data), "\n") {
		if i := strings.IndexByte(line, '#'); i >= 0 {
			line = line[:i]
		}
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		fields := strings.Split(line, ",")
		for i := range fields {
			fields[i] = strings.TrimSpace(fields[i])
		}
		if names == nil {
			if fields[0] != "region" || len(fields) < 2 {
				return nil, fmt.Errorf("bad header")
			}
			names = fields[1:]
			continue
		}
		if len(rows) >= len(names) || len(fields) != len(names)+1 || fields[0] != names[len(rows)] {
			return nil, fmt.Errorf("bad row %q", line)
		}
		row := make([]float64, len(names))
		for j := range names {
			v, err := strconv.ParseFloat(fields[j+1], 64)
			if err != nil || v < 0 {
				return nil, fmt.Errorf("bad value %q", fields[j+1])
			}
			row[j] = v
		}
		rows = append(rows, row)
	}
	if names == nil || len(rows) != len(names) {
		return nil, fmt.Errorf("incomplete matrix")
	}
	for i := range rows {
		for j := 0; j < i; j++ {
			if math.Abs(rows[i][j]-rows[j][i]) > 1e-9 {
				return nil, fmt.Errorf("matrix not symmetric")
			}
		}
	}
	return rows, nil
}
