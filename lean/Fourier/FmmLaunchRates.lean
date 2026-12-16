import Fourier.FmmOfferLoader

/-!
# Concrete dictionary and launch-layer resource bounds

The dictionary can be held open for an arbitrary sequence of launches.
Its forward and inverse costs are paid once. The complete loader price
is for all lanes, including controls and synthesis operands. The final
rotation or sign itself is charged separately.
-/

namespace Fourier.Fmm.LaunchCost
open CliffordT CliffordT.Boolean FiniteExterior Layout Shared Rect Integer
variable (a : Plan)

def g := ceilLog (4*a.d+4)
def h := height a+1

theorem tags : 2^g a ≤ 8*a.D := by
  have e := a.rounds_bound
  change 4*2^g a ≤ 32*a.D at e
  omega

theorem slots : 2^h a ≤ 8*a.K := by
  have e := (capacity a).2
  rw [h,pow_succ]
  omega

theorem depth : h a+1 ≤ 4*a.D := by
  have := a.width_bound
  have := a.size_pos
  unfold h height
  omega

theorem grow (i j : ℕ) (e : i ≤ j) : a.K*a.D^i ≤ a.K*a.D^j :=
  Nat.mul_le_mul_left _ (Nat.pow_le_pow_right a.size_pos e)

theorem masks : 2^h a*(3*a.R) ≤ 720*a.K*a.D := by
  exact (Nat.mul_le_mul (slots a) (Nat.mul_le_mul_left 3 a.record_bound)).trans (by ring_nf; exact le_rfl)

theorem one : Rect.Bank.price (h a) a.d a.R ≤ 300000*a.K*a.D^3 := by
  have p : 2^(h a+1) ≤ 16*a.K := by rw [pow_succ]; have e := slots a; omega
  have q : 11*(a.d+4) ≤ 44*a.D := by have := a.depth; omega
  have r : a.d+4+1+(a.d+1)+a.R+1 ≤ 37*a.D := by
    have := a.depth
    have := a.record_bound
    omega
  have m := Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul_left 50 (slots a))
    (Nat.pow_le_pow_left (depth a) 2)) r
  rw [Rect.Bank.price]
  linarith only [Nat.mul_le_mul p q,m,grow a 1 3 (by decide),Nat.zero_le (a.K*a.D^3)]

theorem all : Rect.Bank.bill (g a) (h a) a.d a.R ≤ 3000000*a.K*a.D^4 := by
  have p := Nat.mul_le_mul (tags a) (one a)
  have q := Nat.mul_le_mul (slots a) (Nat.mul_le_mul (tags a) (Nat.mul_le_mul_left 3 a.record_bound))
  rw [Rect.Bank.bill]
  linarith only [p,q,grow a 2 4 (by decide),Nat.zero_le (a.K*a.D^4)]

theorem twin {c : ℕ} (hc : c ≤ 720*a.K*a.D) :
    Rect.Bank.twoCash (g a) (h a) a.d a.R c ≤ 7000000*a.K*a.D^4 := by
  unfold Rect.Bank.twoCash Rect.Bank.oneCash
  linarith only [hc,all a,grow a 1 4 (by decide),Nat.zero_le (a.K*a.D^4)]

theorem guard_budget : Guard.price (g a) (h a) a.d a.R ≤ 4000000*a.K*a.D^4 := by
  have p : a.d+1+a.R+1 ≤ 32*a.D := by have := a.record_bound; have := a.depth; omega
  have q : 10*a.R+2 ≤ 302*a.D := by have := a.record_bound; have := a.size_pos; omega
  have m := Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul_left 50 (slots a))
    (Nat.pow_le_pow_left (depth a) 2)) p
  rw [Guard.price]
  linarith only [all a,m,Nat.mul_le_mul (slots a) q,grow a 1 4 (by decide),
    grow a 3 4 (by decide),Nat.zero_le (a.K*a.D^4)]

theorem operands : 16*a.d+6+50*(a.R+10)^2 ≤ 81000*a.D^2 := by
  have e : a.R+10 ≤ 40*a.D := by have := a.record_bound; have := a.size_pos; omega
  have p : 16*a.d+6 ≤ 16*a.D := by have := a.depth; omega
  have q : a.D ≤ a.D^2 := by
    simpa only [pow_one] using Nat.pow_le_pow_right a.size_pos (by decide : 1 ≤ 2)
  linarith only [p,q,Nat.pow_le_pow_left e 2,Nat.zero_le (a.D^2)]

theorem tree_width : a.R+a.R+1 ≤ 61*a.D := by
  have := a.record_bound
  have := a.size_pos
  omega

theorem offer_width : Offer.width a ≤ 346*a.D := by
  have := a.record_bound
  have := a.b_bound
  have := a.size_pos
  unfold Offer.width Operands.digits
  omega

variable {a} {k m c : ℕ}

theorem discount (hk : k ≤ 2^h a) : k ≤ 8*a.K := hk.trans (slots a)

theorem tree (A : Layer m c k (h a) a.d a.R (g a)) (hc : c ≤ 720*a.K*a.D)
    (hk : k ≤ 2^h a) (j : Fin (a.d+1)) :
    Rect.Bank.twoCash (g a) (h a) a.d a.R c + k*(a.R+a.R+1) ≤ 10^7*a.K*a.D^4 ∧
    (A.loader j).word.length ≤ 10^9*a.K*a.D^4 := by
  have p := twin a hc
  have q := Nat.mul_le_mul (discount hk) (tree_width a)
  have e : Rect.Bank.twoCash (g a) (h a) a.d a.R c + k*(a.R+a.R+1) ≤ 10^7*a.K*a.D^4 := by
    linarith only [p,q,grow a 1 4 (by decide),Nat.zero_le (a.K*a.D^4)]
  exact ⟨e,(A.loader j).price.trans (by
    linarith only [e,Nat.zero_le (k*(a.R+a.R+1)),Nat.zero_le (a.K*a.D^4)])⟩

theorem offer (D : Rack a m c (h a) (g a)) (ix : Fin k ↪ Fin (2^h a))
    (hc : c ≤ 720*a.K*a.D) :
    (D.batch ix).size k + k*Offer.width a ≤ 10^7*a.K*a.D^4 ∧
    (D.loader ix).word.length ≤ 10^9*a.K*a.D^4 := by
  have hk : k ≤ 2^h a := by simpa using Fintype.card_le_of_injective ix ix.injective
  have p := Nat.mul_le_mul (discount hk) (operands a)
  have q := Nat.mul_le_mul (discount hk) (offer_width a)
  have e : (D.batch ix).size k + k*Offer.width a ≤ 10^7*a.K*a.D^4 := by
    linarith only [D.size ix,hc,all a,p,q,grow a 1 4 (by decide),grow a 2 4 (by decide),
      Nat.zero_le (a.K*a.D^4)]
  exact ⟨e,(D.loader ix).price.trans (by
    linarith only [e,Nat.zero_le (k*Offer.width a),Nat.zero_le (a.K*a.D^4)])⟩

theorem guard (G : Guard m c (h a) a.d a.R (g a)) (hc : c ≤ 720*a.K*a.D) :
    G.work + 2^h a ≤ 10^7*a.K*a.D^4 ∧ G.word.length ≤ 10^9*a.K*a.D^4 := by
  have r := grow a 0 4 (by decide)
  rw [pow_zero,mul_one] at r
  constructor
  · linarith only [G.scratch,hc,guard_budget a,slots a,grow a 1 4 (by decide),r,
      Nat.zero_le (a.K*a.D^4)]
  · linarith only [G.gates,hc,guard_budget a,slots a,grow a 1 4 (by decide),r,
      Nat.zero_le (a.K*a.D^4)]

theorem catalog (C : Catalog a m 0 (height a)) :
    C.batch.size (2^h a) ≤ 720*a.K*a.D :=
  C.price.trans (by rw [zero_add]; exact masks a)

theorem install (a : Plan) :
    Physical.wires a ≤ 10^21*a.K*a.D^5 ∧
    (MassCircuit.install (Physical.src a) (height a)).length ≤ 10^24*a.K*a.D^6 ∧
    (reverse (MassCircuit.install (Physical.src a) (height a))).length ≤ 10^24*a.K*a.D^6 := by
  have e := (MassCircuit.install_price (Physical.src a) (height a)).trans (Physical.gates a)
  exact ⟨Physical.space a,e,(reverse_length _).trans_le e⟩

end Fourier.Fmm.LaunchCost
