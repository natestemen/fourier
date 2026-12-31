import Fourier.StaircaseParticleSampler
import Fourier.FmmOfferBinding

/-!
# The signed flag turn on the joint bank

The final bit of each loaded response carries its sign. A Z on each
of those bits, before the lane rotations, gives the tensor product of
signed turns. Loading and unloading are each charged once.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Particle.Offer
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Synthesis Exterior Exterior.Batch
open Fmm.Rect

variable {T : Type} [Fintype T] {m c k n d j b : ℕ} (a : Plan) (K : Routine)
    (L : Loader m c k d) (E : LaneMap T n m k)
    (u : Fin n) (p : Fin (b+b+1) ↪ Fin d) (h : b ≤ 2*j) (s : Fin d)
    (f : T → Bits n → Bits d)

def phases (m c k j : ℕ) :=
  signs (fun i : Fin k => Source.wires (extra _ (Ratio.work a j)) (Loader.port m c k d i s))

def inside (w : Fin k ↪ Fin m) :=
  phases a s m c k j ++ (show Circuit (m+c+k*d+Ratio.work a j+1) from sequence (Loader.target c d w)
    (fun i => Ratio.word (Ratio.field m c p i) h a K))

def word (w : Fin k ↪ Fin m) :=
  surround (Ratio.work a j) L.word (inside (c := c) a K p h s w)

def diagonal (t : T) : Op (Bits n) := Matrix.diagonal fun x => sign (f t x s)

def signed (t : T) : Op (Bits n) := coin u (Ratio.theta p f t) * diagonal s f t

theorem price (w : Fin k ↪ Fin m) :
    (word a K L p h s w).length ≤ 2*L.word.length + (k + k*Ratio.price a K j) := by
  rw [word,surround_length,inside,List.length_append,phases,signs,List.length_ofFn]
  exact Nat.add_le_add_left (Nat.add_le_add_left
    (collected (Loader.target c d w) (fun i =>
      Ratio.compiled (Ratio.field m c p i) h a K)).price _) _

variable (locality : ∀ t z i, L.answer (E.encode (t,z)) i = f t (z i))
    (stable : ∀ t x, f t (CliffordT.flip u x) = f t x)

include locality in
theorem phases_act (j : ℕ) (z : Block T k (Bits n)) :
    eval (phases a s m c k j) (Code.encode (raised (Ratio.work a j) (L.loaded E.encode)) z) =
      Code.encode (raised (Ratio.work a j) (L.loaded E.encode)) (mix (diagonal s f) z) := by
  apply mix_columns
  intro t x
  rw [Fintype.sum_eq_single x]
  · rw [phases,signs_basis]
    simp only [tensor,Matrix.of_apply,diagonal,Matrix.diagonal_apply_eq]
    congr 1
    apply Finset.prod_congr rfl
    intro i _
    change sign (Source.pad (extra _ (Ratio.work a j)) (L.loaded E.encode (t,x))
      (Source.wires _ (Loader.port m c k d i s))) = _
    rw [Source.pad_wire,L.get,locality]
  · intro y ne
    obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
    have hz : tensor k (diagonal s f t) y x = 0 :=
      Finset.prod_eq_zero (Finset.mem_univ i) (Matrix.diagonal_apply_ne _ hi)
    rw [hz,zero_smul]

omit [Fintype T] in
theorem diagonal_iso (t : T) : (diagonal s f t)ᴴ * diagonal s f t = 1 := by
  ext x y
  by_cases e : x = y
  · subst y
    cases h : f t x s <;> simp [diagonal,sign,h]
  · simp [diagonal,e]

include stable in
omit [Fintype T] in
theorem signed_iso (t : T) : (signed u p s f t)ᴴ * signed u p s f t = 1 :=
  product_iso (coin_columns _ _ (fun x => by rw [Ratio.theta,Ratio.theta,stable]))
    (diagonal_iso _ _ _)

include locality stable in
theorem error (z : Block T k (Bits n)) :
    dist (eval (word a K L p h s (E.wire u)) (Ratio.blank a E c d j z))
      (Ratio.blank a E c d j (mix (signed u p s f) z)) ≤ k*Fmm.Gate.allowance a*‖z‖ := by
  have e := Ratio.layer_error a K L E u p h f locality stable (mix (diagonal s f) z)
  rw [Ratio.layer,Ratio.blank,through (Ratio.work a j) (L.action E.encode),
    mix_norm (diagonal_iso s f)] at e
  rw [word,Ratio.blank,through (Ratio.work a j) (L.action E.encode),inside,eval_append,
    phases_act a L E s f locality,show mix (signed u p s f) z =
      mix (fun t => coin u (Ratio.theta p f t)) (mix (diagonal s f) z) from mix_mul _ _ _]
  exact e

section Final

open Fmm (Rack)
variable {g y : ℕ} (R : Rack a m c y g) (ix : Fin k ↪ Fin (2^y))
    (sel : Fmm.Offer.Selection n a.d g) (rows cols : T → Dictionary y a.d)

abbrev count (a : Plan) := 2*Fmm.Operands.digits a
def fields (a : Plan) : Fin (count a + count a + 1) ↪ Fin (Fmm.Offer.width a) :=
  ⟨Fin.castSucc,Fin.castSucc_injective _⟩
def neg (a : Plan) : Fin (Fmm.Offer.width a) := Fin.last _

def wires := m + (R.batch ix).size k + k*Fmm.Offer.width a +
  Ratio.work a (Fmm.Operands.digits a) + 1

def flag : Circuit (wires a R ix) :=
  word a K (R.loader ix) (fields a) (le_refl _) (neg a) (E.wire sel.target)

def code := Ratio.blank a E ((R.batch ix).size k) (Fmm.Offer.width a) (Fmm.Operands.digits a)

def turn := signed sel.target (fields a) (neg a) (Rack.response a sel rows cols)

omit [Fintype T] in
theorem stable_response (t : T) (x : Bits n) :
    Rack.response a sel rows cols t (CliffordT.flip sel.target x) =
      Rack.response a sel rows cols t x := by
  rw [Rack.response,Rack.response,Rack.localToken,Rack.localToken,sel.stable]

omit [Fintype T] in
theorem turn_iso (t : T) : (turn a sel rows cols t)ᴴ * turn a sel rows cols t = 1 :=
  signed_iso _ _ _ _ (stable_response a sel rows cols) _

theorem flag_error (ok : R.Represents E sel ix rows cols) (z : Block T k (Bits n)) :
    dist (eval (flag a K E R ix sel) (code a E R ix z))
      (code a E R ix (mix (turn a sel rows cols) z)) ≤ k*Fmm.Gate.allowance a*‖z‖ :=
  error a K (R.loader ix) E _ _ (le_refl _) _ _ ok.locality (stable_response a sel rows cols) z

open Fmm.LaunchCost

omit [Fintype T] in
theorem bounds (R : Rack a m c (Fmm.LaunchCost.h a) (Fmm.LaunchCost.g a))
    (ix : Fin k ↪ Fin (2^Fmm.LaunchCost.h a))
    (sel : Fmm.Offer.Selection n a.d (Fmm.LaunchCost.g a))
    (hc : c ≤ 720*a.K*a.D) :
    (flag a K E R ix sel).length ≤ 10^11*(K.factor+1)*a.K*a.D^5 ∧
      wires a R ix ≤ m+10^9*a.K*a.D^4 := by
  have small : Fmm.Operands.digits a ≤ 200*a.D := by
    have := a.record_bound
    have := a.b_bound
    have := a.size_pos
    unfold Fmm.Operands.digits
    omega
  have hk : k ≤ 8*a.K := discount (a := a)
    (by simpa using Fintype.card_le_of_injective ix ix.injective)
  obtain ⟨width,cost⟩ := Fmm.LaunchCost.offer R ix hc
  constructor
  · apply (price a K (R.loader ix) (fields a) le_rfl (neg a) (E.wire sel.target)).trans
    have h₀ := grow a 0 5 (by decide)
    rw [pow_zero,mul_one] at h₀
    linarith only [hk,h₀,cost,Nat.mul_le_mul hk (Ratio.rotations a K small),
      grow a 4 5 (by decide),Nat.zero_le (K.factor*a.K*a.D^5),Nat.zero_le (a.K*a.D^5)]
  · have t : 1 ≤ a.D^2 := Nat.one_le_pow _ _ a.size_pos
    have e : a.D^2 ≤ a.K*a.D^2 := Nat.le_mul_of_pos_left _ a.positive
    unfold wires
    linarith only [width,t,e,grow a 2 4 (by decide),Ratio.scratch a small]

end Final
end Fourier.Staircase.Particle.Offer
