import Fourier.PieriSeed
import Fourier.StripCharacter

/-!
# Stable block exchange restricted to a subsequence

An interval can start or end anywhere in a larger word. When only a
subsequence of letters is retained, its induced rank permutation is
again the stable exchange, with the three cuts obtained by counting
retained letters. This also applies to one repeated pending color.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Strip StripSeed Equiv Finset

structure Plan (N : ℕ) where
  a : ℕ
  b : ℕ
  c : ℕ
  ab : a ≤ b
  bc : b ≤ c
  fit : c ≤ N

variable {N n k : ℕ}

def prior (f : Fin n → Fin N) (t : ℕ) := (univ.filter (fun i => (f i).val < t)).card

theorem prior_mono (f : Fin n → Fin N) : Monotone (prior f) := by
  intro i j ij
  exact card_le_card fun _ h => mem_filter.mpr ⟨mem_univ _,(mem_filter.mp h).2.trans_le ij⟩

theorem prior_le (f : Fin n → Fin N) (t : ℕ) : prior f t ≤ n := by
  simpa using card_le_univ (univ.filter (fun i => (f i).val < t))

theorem prior_iff {f : Fin n → Fin N} (inc : StrictMono f) (t : ℕ) (i : Fin n) :
    i.val < prior f t ↔ (f i).val < t := by
  constructor
  · intro lo
    by_contra! hi
    have sub : univ.filter (fun j => (f j).val < t) ⊆ Iio i := by
      intro j hj
      exact mem_Iio.mpr (inc.lt_iff_lt.mp ((mem_filter.mp hj).2.trans_le hi))
    exact lo.not_ge ((card_le_card sub).trans_eq (Fin.card_Iio i))
  · intro lt
    have sub : Iic i ⊆ univ.filter (fun j => (f j).val < t) :=
      fun j hj => mem_filter.mpr ⟨mem_univ _,lt_of_le_of_lt (inc.monotone (mem_Iic.mp hj)) lt⟩
    exact (Fin.card_Iic i).symm.le.trans (card_le_card sub)

namespace Plan
variable (P : Plan N)

def x := P.b - P.a
def y := P.c - P.b

def interval := band P.a N (P.x + P.y) (by
  have := P.ab
  have := P.bc
  have := P.fit
  unfold x y
  omega)

def perm := P.interval.embed (exchange P.x P.y)

theorem sign : Perm.sign P.perm = (-1 : ℤˣ) ^ (P.x * P.y) := by
  rw [perm,← exchange_sign]
  exact Perm.sign_extendDomain _ (Equiv.ofInjective P.interval.slot P.interval.inj)

private theorem xmove {a b : ℕ} (i : Fin a) :
    (exchange a b (i.castAdd b)).val = b+i.val := by
  simp only [exchange,Equiv.trans_apply,finAddFlip_apply_castAdd,finCongr_apply,
    Fin.val_cast,Fin.val_natAdd]

private theorem ymove {a b : ℕ} (i : Fin b) :
    (exchange a b (i.natAdd a)).val = i.val := by
  simp only [exchange,Equiv.trans_apply,finAddFlip_apply_natAdd,finCongr_apply,
    Fin.val_cast,Fin.val_castAdd]

theorem at_slot (i : Fin N) :
    (P.perm i).val =
      if i.val < P.a then i.val else if i.val < P.b then i.val + P.y
      else if i.val < P.c then i.val - P.x else i.val := by
  have := P.ab
  have := P.bc
  by_cases j : i ∈ Set.range P.interval.slot
  · obtain ⟨j,rfl⟩ := j
    have act : P.perm (P.interval.slot j) = P.interval.slot (exchange P.x P.y j) :=
      Perm.extendDomain_apply_image _ (Equiv.ofInjective P.interval.slot P.interval.inj) j
    rw [act]
    cases j using Fin.addCases with
    | left j =>
      have lt := j.isLt
      simp only [interval,band,xmove,Fin.val_castAdd]
      simp only [x,y] at *
      split_ifs <;> omega
    | right j =>
      have lt := j.isLt
      simp only [interval,band,ymove,Fin.val_natAdd]
      simp only [x,y] at *
      split_ifs <;> omega
  · have off : P.perm i = i :=
      Perm.extendDomain_apply_not_subtype _ (Equiv.ofInjective P.interval.slot P.interval.inj) j
    have no : i.val < P.a ∨ P.c ≤ i.val := by
      by_contra! hn
      apply j
      refine ⟨⟨i.val - P.a,by unfold x y; omega⟩,?_⟩
      exact Fin.ext (Nat.add_sub_of_le hn.1)
    rw [off]
    split_ifs <;> omega

def onList (f : Fin n → Fin N) : Plan n :=
  ⟨prior f P.a,prior f P.b,prior f P.c,prior_mono f P.ab,prior_mono f P.bc,prior_le f P.c⟩

theorem inverts {i j : Fin N} (lt : i < j) :
    P.perm j < P.perm i ↔ (¬ i.val < P.a) ∧ i.val < P.b ∧ (¬ j.val < P.b) ∧ j.val < P.c := by
  have := P.ab
  have := P.bc
  rw [Fin.lt_def,P.at_slot,P.at_slot]
  unfold x y
  split_ifs <;> omega

theorem induced {f : Fin n → Fin N} (inc : StrictMono f) (i j : Fin n) :
    (P.onList f).perm i < (P.onList f).perm j ↔ P.perm (f i) < P.perm (f j) := by
  have line {i j : Fin n} (lt : i < j) :
      (P.onList f).perm j < (P.onList f).perm i ↔ P.perm (f j) < P.perm (f i) := by
    rw [(P.onList f).inverts lt,P.inverts (inc lt)]
    simp only [onList,prior_iff inc]
  rcases lt_trichotomy i j with lt|eq|gt
  · have e := (P.onList f).perm.injective.ne lt.ne
    have h := P.perm.injective.ne (inc lt).ne
    have := line lt
    omega
  · simp [eq]
  · exact line gt

theorem sorted {f : Fin n → Fin N} (inc : StrictMono f) :
    StrictMono (fun j => P.perm (f ((P.onList f).perm⁻¹ j))) := by
  intro i j lt
  exact (P.induced inc _ _).mp (by simpa using lt)

theorem rank_action (a : Mask n k) (g : Plan (n+k)) :
    rank g.perm a = (g.onList (slot a)).perm := by
  let r := (g.onList (slot a)).perm
  have inc : StrictMono (rank g.perm a * r⁻¹ : GroupN n) := by
    intro i j lt
    apply (slots_increasing (move g.perm a)).lt_iff_lt.mp
    rw [Perm.mul_apply,Perm.mul_apply,move_active,move_active]
    exact g.sorted (slots_increasing a) lt
  have eq : rank g.perm a * r⁻¹ = 1 := Equiv.ext fun i => le_antisymm (inc.le_id i) (inc.id_le i)
  exact mul_inv_eq_one.mp eq

end Plan
end Fourier.Young.Cut.Panel
