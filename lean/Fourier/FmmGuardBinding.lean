import Fourier.FmmDictionarySpec

/-!
# Lane-local guard payload

The shared root count and independent exact-address membership query
give one failure bit per lane. The result is invariant under changing
the marker wire and under changing any partner digit. On arbitrary raw
states it is still given by the same two integer sums.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior Rect

namespace Guard
variable {m c k h d b g n : ℕ} {T : Type*} (G : Guard m c h d b g)

def loader (ix : Fin k ↪ Fin (2^h)) : Loader m G.work k 1 :=
  ⟨G.pairs.run.tape,fun i _ => G.pairs.output (ix i)⟩

theorem loader_price (ix : Fin k ↪ Fin (2^h)) :
    (G.loader ix).word.length ≤ 30*(c+price g h d b)+k := by
  apply (G.loader ix).price.trans
  rw [mul_one]
  exact Nat.add_le_add_right (Nat.mul_le_mul_left _ G.scratch) _

def failed (D S : Dictionary h d) (b : ℕ) (side : Bool) (q : Command d) :=
  Mark.failed (D.root b side q.slot q.query) (S.find b q.query)

theorem search_eq (x : Bits m) (hz : G.sources.tape.values x G.sources.z = false)
    (ho : G.sources.tape.values x G.sources.one = true) (i : Fin (2^h)) :
    G.lookup.result.number x (Gather.ask i) =
      (G.sources.dictionary x).find b (G.targets.tape.values x ∘ G.targets.request i) := by
  let e := Rect.Bank.oneCash_ge g h d b c
  have hz' : G.lookup.tape.values x G.lookup.z = false := (G.also.use e x _).trans hz
  have ho' : G.lookup.tape.values x G.lookup.one = true := (G.also.use e x _).trans ho
  refine (G.lookup.query x hz' ho' i).trans (congrArg (· % 2^b) ?_)
  apply Finset.sum_congr rfl
  intro j _
  have s : G.lookup.tape.values x ∘ G.lookup.source j = (G.sources.dictionary x).source j :=
    funext fun u => G.also.use e x _
  have t : G.lookup.tape.values x ∘ G.lookup.request i =
      G.targets.tape.values x ∘ G.targets.request i := funext fun u => G.keeps.use e x _
  have v : read G.lookup.tape (G.lookup.val j) x = (G.sources.dictionary x).weight j :=
    G.also.read e x _
  rw [s,t,v]

theorem marker_spec (x : Bits m) (hz : G.targets.tape.values x G.targets.z = false)
    (ho : G.targets.tape.values x G.targets.one = true)
    (hz' : G.sources.tape.values x G.sources.z = false)
    (ho' : G.sources.tape.values x G.sources.one = true) (i : Fin (2^h)) (p : Fin (m+c)) :
    G.marker x i = failed (G.targets.dictionary x) (G.sources.dictionary x) b G.side
      (G.targets.record G.addr x i p) := by
  rw [G.marker_eq x hz,G.search_eq x hz' ho',G.targets.root_at _ _ _ hz ho]
  rfl

def response (D S : T → Dictionary h d) (r : Route n d g) (t : T) (x : Bits n) : Bits 1 :=
  fun _ => failed (D t) (S t) b G.side (r.command x)

theorem stable (D S : T → Dictionary h d) (r : Route n d g)
    (disjoint : ∀ j, r.addr j ≠ r.enabled) (off : ∀ j, r.source j ≠ r.enabled)
    (t : T) (x : Bits n) :
    G.response D S r t (CliffordT.flip r.enabled x) = G.response D S r t x := by
  have a : CliffordT.flip r.enabled x ∘ r.addr = x ∘ r.addr := funext fun j => flip_other (disjoint j) _
  have s : CliffordT.flip r.enabled x ∘ r.source = x ∘ r.source := funext fun j => flip_other (off j) _
  funext p
  simp only [response,failed,Route.command,a,s]

end Guard

namespace Catalog
variable {a : Plan} {n m k h g : ℕ} {T : Type*} (C : Catalog a m 0 h)
    (E : LaneMap T n m k) (r : Route n a.d g) (side : Bool) (small : k ≤ 2^(h+1))

def guard : Guard m (C.batch.size (2^(h+1))) (h+1) a.d a.R g :=
  ⟨(C.layer E r side small).bank,(C.layer E r (!side) small).bank,rfl,
    (C.layer E r side small).addr,side⟩

def retained (t : T) : Dictionary (h+1) a.d :=
  (C.layer E r side small).bank.dictionary (E.encode (t,fun _ _ => false))

theorem guard_locality
    (fixed : ∀ t z, C.Fixed (E.encode (t,z)) (E.encode (t,fun _ _ => false)))
    (t : T) (z : Fin k → Bits n) (i : Fin k) :
    let G := C.guard E r side small
    (G.loader (request small)).answer (E.encode (t,z)) i =
      G.response (C.retained E r side small) (C.retained E r (!side) small) r t (z i) := by
  let G := C.guard E r side small
  let A := C.layer E r side small
  let B := C.layer E r (!side) small
  have U : A.Represents E r (C.retained E r side small) :=
    represents E r side small fixed
  have V : B.Represents E r (C.retained E r (!side) small) :=
    represents E r (!side) small fixed
  funext l
  refine (G.marker_spec (E.encode (t,z)) (U.zero _ _) (U.one _ _) (V.zero _ _) (V.one _ _)
    (A.request i) (A.enabled i)).trans ?_
  change Guard.failed (A.bank.dictionary _) (B.bank.dictionary _) a.R side
      (A.bank.record A.addr _ (A.request i) (A.enabled i)) = _
  rw [U.dictionary,V.dictionary,U.lane]
  rfl

end Catalog
end Fourier.Fmm
