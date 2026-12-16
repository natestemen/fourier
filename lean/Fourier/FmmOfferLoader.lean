import Fourier.FmmOffer

/-!
# A shared transduction loader

The two root gathers are each run once. The per-lane jobs only append
the local difference, sign, and three multiplications. No other lane
can affect the loaded payload at a given site.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic FiniteExterior Compare
open Rect.Bank Offer

namespace Rack
variable {a : Plan} {m c k h g : ℕ} (D : Rack a m c h g)

def terms (i : Fin (2^h)) : Terms a m (limit a g h c) :=
  ⟨D.roots.tape,tap a g h D.rows.z,tap a g h D.rows.one,
    tap a g h ∘ D.cols.request i,tap a g h ∘ D.rows.request i,tap a g h (D.active i),
    D.row i,D.col i⟩

variable (ix : Fin k ↪ Fin (2^h))

def batch : Arithmetic.Batch (Fin (Offer.width a)) m (limit a g h c) where
  endAt _ l := Terms.last a l
  ge _ _ := Terms.ge _ _
  make i _ e Q :=
    let u := if hi : i < k then ix ⟨i,hi⟩ else Mark.Pairs.slot h 0
    ((D.terms u).extend e Q).job
  keeps _ _ _ _ := Terms.keeps _

def computed := (D.batch ix).compile D.roots.tape (tap a g h D.rows.z) k

def loader : Loader m ((D.batch ix).size k) k (Offer.width a) :=
  ⟨(D.computed ix).tape,fun i j => (D.computed ix).output (i.val,j)⟩

theorem size : (D.batch ix).size k ≤
    c + 2*bill g h a.d a.R + k*(16*a.d+6+50*(a.R+10)^2) := by
  refine ((D.batch ix).size_le (m := k) (c := 16*a.d+6+50*(a.R+10)^2)
    (fun _ _ _ => Terms.price _ _)).trans ?_
  unfold limit twoCash oneCash
  omega

theorem cost : (D.loader ix).word.length ≤
    30*(c + 2*bill g h a.d a.R + k*(16*a.d+6+50*(a.R+10)^2)) + k*Offer.width a :=
  (D.loader ix).price.trans (Nat.add_le_add_right (Nat.mul_le_mul_left _ (D.size ix)) _)

theorem compute (x : Bits m) (hz : D.rows.tape.values x D.rows.z = false)
    (ho : D.rows.tape.values x D.rows.one = true) (i : Fin k) :
    (D.loader ix).answer x i = ((D.terms (ix i)).token x).bits a := by
  let spec := fun j (v : Bits (Offer.width a)) =>
    ∀ hj : j < k, v = ((D.terms (ix ⟨j,hj⟩)).token x).bits a
  refine (D.batch ix).compile_correct D.roots.tape _ x spec ?_ i i.isLt i.isLt
  intro j hj l e Q keep hj'
  let v := D.terms (ix ⟨j,hj⟩)
  have h : Keeps v.P Q := keep
  have z : v.P.values x v.z = false := (D.keeps.use (twoCash_ge _ _ _ _ _) x _).trans hz
  have o : v.P.values x v.one = true := (D.keeps.use (twoCash_ge _ _ _ _ _) x _).trans ho
  simp only [batch,dif_pos hj]
  exact ((v.extend e Q).correct x ((h.use e x _).trans z) ((h.use e x _).trans o)).trans
    (congrArg (Token.bits a) (v.token_extend e Q h x))

end Rack
end Fourier.Fmm
