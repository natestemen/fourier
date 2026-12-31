import Fourier.StaircaseExterior

/-!
# Two tag bits inside the antisymmetrizer's label bank

For capacity `K = 2^h`, dummy labels occupy `[0,K)` and the sources
occupy `[K,2K)`. A separate band for every other signal uses the
numbers `(2j+1) * 2K`. The bits at offsets h and h+1 distinguish these
three cases, including on failure states. This is a layout of the
signal alphabet. The launch words must respect this layout on all
those states, even when their controls or flags are nonzero.
-/

open scoped Classical Matrix
namespace Fourier.Staircase.Particle.Tagged
open FiniteExterior CliffordT CliffordT.Antisym CliffordT.Boolean
open Boolean.Arithmetic.Transfer Exterior.Padding
variable {q h w t : ℕ} {X : Type} [Fintype X] [LinearOrder X]

theorem digit_at (x : ℕ) (hi : h < w) :
    Digit.binary w x ⟨h,hi⟩ = decide (x / 2^h % 2 = 1) := by
  induction w generalizing h x with
  | zero => omega
  | succ w ih =>
    cases h with
    | zero =>
      change Digit.binary _ x 0 = _
      simp [Digit.binary]
    | succ h =>
      change Digit.binary _ x (Fin.succ ⟨h,by omega⟩) = _
      rw [Digit.binary,Fin.cons_succ,ih,Nat.div_div_eq_div_mul,pow_succ']

variable (a : Plan)

def data := wires a.height (Antisym.bits a)
def payload := Antisym.bits a - (a.height+2)
abbrev Lane (t : ℕ) := Fin t ⊕ₗ Fin (2^payload a)
abbrev Both (t : ℕ) := Alphabet (2^a.height) (Lane a t)

theorem room : a.height+2 ≤ Antisym.bits a := by
  have h := levels a.round (show 2^a.height ≤ a.round.K from le_rfl)
  have := a.round.width_bound
  have := a.round.size_pos
  unfold Antisym.bits seedBits
  omega

def number (x : Both a t) : ℕ :=
  Sum.elim Fin.val (fun s => Sum.elim (fun r : Fin t => 2^a.height + r.val)
    (fun j : Fin (2^payload a) => (2*j.val+1)*2^(a.height+1)) (ofLex s)) (ofLex x)

theorem signal_low (j : ℕ) :
    2^(a.height+1) ≤ (2*j+1)*2^(a.height+1) :=
  Nat.le_mul_of_pos_left _ (by omega)

theorem signal_high (j : Fin (2^payload a)) :
    (2*j.val+1)*2^(a.height+1) < 2^Antisym.bits a := by
  have eq : payload a + 1 + (a.height+1) = Antisym.bits a := by
    unfold payload
    have := room a
    omega
  calc
    _ < 2^(payload a+1)*2^(a.height+1) :=
      Nat.mul_lt_mul_of_pos_right (by rw [pow_succ]; omega) (by positivity)
    _ = _ := by rw [← pow_add,eq]

variable (cap : t ≤ a.K)

include cap in
theorem number_lt (x : Both a t) : number a x < 2^Antisym.bits a := by
  have small : t ≤ 2^a.height := cap.trans a.covered
  have h : 2^(a.height+1) ≤ 2^Antisym.bits a :=
    Nat.pow_le_pow_right (by decide) (by have := room a; omega)
  rw [pow_succ] at h
  obtain ⟨i|s,rfl⟩ := toLex.surjective x
  · change i.val < _
    omega
  obtain ⟨i|j,rfl⟩ := toLex.surjective s
  · change 2^a.height+i.val < _
    omega
  · exact signal_high a j

include cap in
theorem number_inj : Function.Injective (number a (t := t)) := by
  have small : t ≤ 2^a.height := cap.trans a.covered
  have low (j : ℕ) : 2^a.height*2 ≤ (2*j+1)*(2^a.height*2) := by
    simpa only [pow_succ] using signal_low a j
  intro x y
  obtain ⟨i|s,rfl⟩ := toLex.surjective x
  · obtain ⟨j|v,rfl⟩ := toLex.surjective y
    · simp [number,Fin.ext_iff]
    obtain ⟨j|j,rfl⟩ := toLex.surjective v
    · simp [number]; omega
    · have := low j
      simp [number,pow_succ]
      omega
  obtain ⟨j|v,rfl⟩ := toLex.surjective y
  · obtain ⟨i|i,rfl⟩ := toLex.surjective s
    · simp [number]; omega
    · have := low i
      simp [number,pow_succ]
      omega
  obtain ⟨i|i,rfl⟩ := toLex.surjective s <;> obtain ⟨j|j,rfl⟩ := toLex.surjective v
  · simp [number,Fin.ext_iff]
  · have := low j
    simp [number,pow_succ]
    omega
  · have := low i
    simp [number,pow_succ]
    omega
  · intro e
    have h : 2*i.val+1 = 2*j.val+1 :=
      Nat.eq_of_mul_eq_mul_right (Nat.two_pow_pos (a.height+1)) e
    rw [show i = j from Fin.ext (by omega)]

def label (x : Both a t) : Codeword (Antisym.bits a) := ⟨number a x,number_lt a cap x⟩

def tag (neg : Bool) : Fin (Antisym.bits a) :=
  ⟨if neg then a.height else a.height+1,by
    split
    · exact lt_trans (Nat.lt_succ_self _) (room a)
    · exact room a⟩

def wire (i : Fin (2^a.height)) (j : Fin (Antisym.bits a)) : Fin (data a) :=
  (position i j).natAdd (Arithmetic.Transfer.width a.height (Antisym.bits a) +
    Arithmetic.Transfer.scratch a.height (Antisym.bits a))

def tests (neg : Bool) : Tests (data a) 0 (2^a.height) where
  tape := .nil
  out i := wire a i (tag a neg)

def device (fit : data a ≤ q) (r l : Circuit q) : Device a (data a) q where
  right := r
  left := l
  cr := 0
  cl := 0
  testRight := tests a false
  testLeft := tests a true
  roomRight := fit
  roomLeft := fit

theorem test_length (fit : data a ≤ q) (neg : Bool) :
    ((tests a neg).word fit).length = 2^a.height := by
  rw [Tests.length]
  simp [tests,Program.cost]

noncomputable section

def bank : Signals a (Lane a t) ↪ Bits (data a) where
  toFun x := second (label a cap ∘ x.2) (Exterior.word x.1)
  inj' := by
    rintro ⟨s,x⟩ ⟨u,y⟩ e
    obtain ⟨h,h'⟩ := second_inj e
    exact Prod.ext (words_inj h') (funext fun i =>
      number_inj a cap (congrArg Fin.val (congrFun h i)))

def indices (e : Fintype.card X = t) : X ≃ Fin t :=
  (Fintype.orderIsoFinOfCardEq X rfl).symm.toEquiv.trans (finCongr e)

def source (e : Fintype.card X = t) : X ↪ Lane a t where
  toFun i := toLex (.inl (indices e i))
  inj' _ _ h := (indices e).injective (Sum.inl.inj (toLex.injective h))

theorem labels_eq (e : Fintype.card X = t) (small : Fintype.card X ≤ a.K)
    (x : Alphabet (2^a.height) X) :
    labels a small x = label a cap (useLive (source a e) x) := by
  obtain ⟨i|i,rfl⟩ := toLex.surjective x <;> rfl

theorem aligned (e : Fintype.card X = t) (small : Fintype.card X ≤ a.K)
    (fit : data a ≤ q) : Aligned a fit fit (bank a cap) small (source a e) := by
  intro s x
  change Source.pad fit (second (labels a small ∘ x) (Exterior.word s)) =
    Source.pad fit (second (label a cap ∘ (useLive (source a e) ∘ x)) (Exterior.word s))
  rw [show labels a small ∘ x = label a cap ∘ (useLive (source a e) ∘ x) from
    funext fun i => labels_eq a cap e small (x i)]

theorem read_wire (x y : Labels a.height (Antisym.bits a)) (i : Fin (2^a.height))
    (j : Fin (Antisym.bits a)) : second x y (wire a i j) = Digit.binary _ (x i).val j := by
  refine (layout_output (c := Arithmetic.Transfer.scratch a.height (Antisym.bits a))
    (Involution.zero (Arithmetic.Transfer.width a.height (Antisym.bits a)))
    (Antisym.packed x y) (position i j)).trans ?_
  simp only [position,Antisym.packed,pack,Arithmetic.Transfer.bank,Fin.snoc_castSucc,Fin.append_left,
    Arithmetic.Transfer.bits,Equiv.symm_apply_apply,padded,Fin.val_castSucc,dif_pos i.isLt]

include cap in
theorem flag (e : Fintype.card X = t) (neg : Bool) (x : Both a t) :
    Digit.binary (Antisym.bits a) (number a x) (tag a neg) =
      paddedFires (source a e) neg x := by
  rw [tag,digit_at]
  obtain ⟨i|s,rfl⟩ := toLex.surjective x
  · have lt : i.val < 2^(a.height+1) := by rw [pow_succ]; omega
    cases neg <;> simp [number,paddedFires,Nat.div_eq_of_lt i.isLt,Nat.div_eq_of_lt lt]
  obtain ⟨i|j,rfl⟩ := toLex.surjective s
  · have live : (toLex (Sum.inl i) : Lane a t) ∈ Set.range (source a e) := by
      obtain ⟨r,rfl⟩ := (indices e).surjective i
      exact ⟨r,rfl⟩
    have lt : i.val < 2^a.height := i.isLt.trans_le (cap.trans a.covered)
    have lo : 2^a.height+i.val < 2^(a.height+1) := by rw [pow_succ]; omega
    change _ = fires (source a e) neg (toLex (.inl i))
    rw [fires,if_pos live]
    cases neg <;> simp [number,Nat.div_eq_of_lt lo,Nat.add_div_left _ (Nat.two_pow_pos _),
      Nat.div_eq_of_lt lt]
  · have miss : (toLex (Sum.inr j) : Lane a t) ∉ Set.range (source a e) := by
      rintro ⟨r,h⟩
      simp [source] at h
    change _ = fires (source a e) neg (toLex (.inr j))
    rw [fires,if_neg miss]
    cases neg
    · simp only [number,ofLex_toLex,Sum.elim_inr,Bool.false_eq_true,↓reduceIte,
        Nat.mul_div_left _ (Nat.two_pow_pos _)]
      simp
    · simp only [number,ofLex_toLex,Sum.elim_inr,↓reduceIte,pow_succ',← Nat.mul_assoc,
        Nat.mul_div_left _ (Nat.two_pow_pos _)]
      simp

theorem fired (e : Fintype.card X = t) (neg : Bool) (s : Seeds a)
    (x : Fin (2^a.height) → Both a t) (i : Fin (2^a.height)) :
    (tests a neg).tape.values (bank a cap (s,x)) ((tests a neg).out i) =
      paddedFires (source a e) neg (x i) :=
  (read_wire a (label a cap ∘ x) (Exterior.word s) i (tag a neg)).trans (flag a cap e neg _)

end
end Fourier.Staircase.Particle.Tagged
