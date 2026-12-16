import Fourier.FmmOfferSemantics

/-!
# Wiring the transduction word to the occupied particle lanes

The flip law holds on all input words, including the two private
failure sectors and padded descriptor addresses.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior Rect

namespace Offer
structure Selection (n d g : ℕ) where
  addr : Word g n
  row : Word (d+1) n
  col : Word (d+1) n
  enabled : Fin n
  target : Fin n
  noAddr : ∀ i, addr i ≠ target
  noRow : ∀ i, row i ≠ target
  noCol : ∀ i, col i ≠ target
  noEnable : enabled ≠ target

namespace Selection
variable {n d g : ℕ} (r : Selection n d g)

def fields (x : Bits n) : Request d :=
  ⟨x ∘ r.row,x ∘ r.col,value (x ∘ r.addr),x r.enabled⟩

theorem stable (x : Bits n) : r.fields (CliffordT.flip r.target x) = r.fields x := by
  have h {w : ℕ} (a : Word w n) (e : ∀ i, a i ≠ r.target) :
      CliffordT.flip r.target x ∘ a = x ∘ a := funext fun i => flip_other (e i) _
  rw [fields,fields,h _ r.noRow,h _ r.noCol,h _ r.noAddr,flip_other r.noEnable]

end Selection
end Offer

namespace Rack
variable {a : Plan} {k m n c h g : ℕ} {T : Type*} (D : Rack a m c h g)
    (E : LaneMap T n m k) (r : Offer.Selection n a.d g) (ix : Fin k ↪ Fin (2^h))
    (R C : T → Dictionary h a.d)

structure Represents : Prop where
  seeded : ∀ t z, D.Seeded (E.encode (t,z))
  rows : ∀ t z, D.rows.dictionary (E.encode (t,z)) = R t
  cols : ∀ t z, D.cols.dictionary (E.encode (t,z)) = C t
  lane : ∀ t z i, D.record (E.encode (t,z)) (ix i) = r.fields (z i)

def localToken (a : Plan) (r : Offer.Selection n a.d g) (R C : T → Dictionary h a.d)
    (t : T) (x : Bits n) := (r.fields x).token a (R t) (C t)

def response (a : Plan) (r : Offer.Selection n a.d g) (R C : T → Dictionary h a.d)
    (t : T) (x : Bits n) := (localToken a r R C t x).bits a

variable {D E r ix R C} (V : D.Represents E r ix R C)
include V

theorem Represents.locality (t : T) (z : Fin k → Bits n) (i : Fin k) :
    (D.loader ix).answer (E.encode (t,z)) i = response a r R C t (z i) := by
  rw [(V.seeded t z).answer,V.lane,V.rows,V.cols]
  rfl

theorem Represents.equivariant (t : T) (z : Fin k → Bits n) (i : Fin k) :
    (D.loader ix).loaded E.encode (t,Function.update z i (CliffordT.flip r.target (z i))) =
      CliffordT.flip (Loader.target ((D.batch ix).size k) (Offer.width a) (E.wire r.target) i)
        ((D.loader ix).loaded E.encode (t,z)) :=
  (D.loader ix).equivariant E.encode r.target (E.wire r.target)
    (fun _ _ _ => E.flipAt _ _ _ _) (response a r R C) V.locality
    (fun t x => by rw [response,response,localToken,localToken,r.stable]) t z i

theorem Represents.payload (t : T) (z : Fin k → Bits n) (i : Fin k) (p : Fin (Offer.width a)) :
    (D.loader ix).loaded E.encode (t,z) (Loader.port m ((D.batch ix).size k) k (Offer.width a) i p) =
      response a r R C t (z i) p :=
  ((D.loader ix).get E.encode (t,z) i p).trans (congrFun (V.locality t z i) p)

end Rack

namespace Catalog
variable {a : Plan} {n m k h g : ℕ} {T : Type*} (C : Catalog a m 0 h)
    (E : LaneMap T n m k) (r : Offer.Selection n a.d g)

def rack : Rack a m (C.batch.size (2^(h+1))) (h+1) g where
  rows := C.bank true (fun i => C.ref E i ∘ r.col) (fun i => C.ref E i ∘ r.row)
  cols := C.bank false (fun i => C.ref E i ∘ r.row) (fun i => C.ref E i ∘ r.col)
  same := rfl
  addr i := lift C.ge ∘ (C.ref E i ∘ r.addr)
  active i := lift C.ge (C.ref E i r.enabled)

theorem for_offer (small : k ≤ 2^(h+1)) (t : T) (z : Fin k → Bits n) (i : Fin k) :
    (C.rack E r).record (E.encode (t,z)) (request small i) = r.fields (z i) := by
  have e (j : Fin n) :
      C.compiled.tape.values (E.encode (t,z)) (lift C.ge (C.ref E (request small i) j)) =
        z i j := by
    rw [C.compiled_read]
    simp [ref,request,E.read]
  exact congrArg₂ (fun (v : Bits (a.d+1) × Bits (a.d+1)) (w : ℕ × Bool) =>
      (⟨v.1,v.2,w.1,w.2⟩ : Offer.Request a.d))
    (congrArg₂ Prod.mk (funext fun p => e (r.row p)) (funext fun p => e (r.col p)))
    (congrArg₂ Prod.mk (congrArg Compare.value (funext fun p => e (r.addr p))) (e r.enabled))

theorem offer (small : k ≤ 2^(h+1))
    (fixed : ∀ t z, C.Fixed (E.encode (t,z)) (E.encode (t,fun _ _ => false))) :
    (C.rack E r).Represents E r (request small)
      (fun t => (C.rack E r).rows.dictionary (E.encode (t,fun _ _ => false)))
      (fun t => (C.rack E r).cols.dictionary (E.encode (t,fun _ _ => false))) := by
  constructor
  · intro t z
    have hz := (C.keeps.use C.ge _ _).trans (fixed t z).xz
    have ho := (C.keeps.use C.ge _ _).trans (fixed t z).xo
    exact ⟨hz,ho,hz,ho⟩
  · intro t z
    exact congrArg₂ Dictionary.mk (funext (fixed t z).label_same)
      (funext ((fixed t z).amount_same true))
  · intro t z
    exact congrArg₂ Dictionary.mk (funext (fixed t z).label_same)
      (funext ((fixed t z).amount_same false))
  · exact C.for_offer E r small

end Catalog
end Fourier.Fmm
