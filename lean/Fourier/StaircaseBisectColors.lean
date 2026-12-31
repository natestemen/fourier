import Fourier.StaircaseBisectDoubling

/-!
# Switch controls and both child permutations from one saved array

The dummy edge is present only in the orbit computation. The last
join uses the input color as the low bit of the pair address. After
that join, dropping the low bit gives the two true child permutations.
-/

noncomputable section
namespace Fourier.Staircase.Bisection.Controls
open Young CliffordT Benes

variable {ι : Type} {n b d C : ℕ} {X : ι → Bits n} {P : File X}
    {g : ι → GroupN b}

theorem File.Perm.pad (h : P.Perm g) (c : P.Constants) :
    P.Perm (fun i => padded (g i)) := by
  intro j
  by_cases realEdge : j.val < b
  · let x : Fin b := ⟨j.val,realEdge⟩
    have e : j = real x := Fin.ext rfl
    rw [e]
    simp only [padded_real]
    exact h x
  have e := padded_dummy (i := j) (n := b)
  have k : key j = 0 := by rw [key,if_neg realEdge]
  simp only [fun i => e (g i) k]
  exact c.num _

theorem File.Colors.asNum {f : ι → Fin b → Bool} (h : P.Colors f) (c : P.Constants) :
    P.Array (fun i j => (f i j).toNat) := by
  intro j
  simpa using (h j).num c 0

def orbitOf (g : ι → GroupN b) (i : ι) :=
  (inputs b).orbit (outputs (g i))

variable (lib : Primitives C) (hd : 1 ≤ d) (bound : b+1 ≤ 2^d)
include lib hd bound

theorem orbit (c : P.Constants) (h : P.Perm g) :
    ∃ Q, P.Grows Q (2 * quoteCost C d (Benes.size b)) ∧ Q.Perm (orbitOf g) := by
  have cap : Benes.size b ≤ 2^d := by unfold Benes.size; omega
  let G := fun i => padded (g i)
  let S := fun _ : ι => (inputs b).mate
  let data := fun i j => (S i j).val
  have values : P.Array data := c.perm _
  obtain ⟨Q,hq,first⟩ := lib.join P (fun _ => 1) G data hd cap c (c.perm _)
    (h.pad c) values (permFits cap S)
  let perm := fun i => S i * G i
  have keys : Q.Perm perm := first
  obtain ⟨R,hr,second⟩ := lib.join Q G perm data hd cap (hq.constants c)
    (hq.perm (h.pad c)) keys (hq.array values) (permFits cap S)
  exact ⟨R,(hq.trans hr).mono (by rw [two_mul]),second⟩

theorem color (c : P.Constants) (h : P.Perm g) :
    ∃ Q, P.Grows Q ((3*depth b+3) * quoteCost C d (Benes.size b)) ∧
      Q.Colors (fun i => input (g i)) := by
  have cap : Benes.size b ≤ 2^d := by unfold Benes.size; omega
  have hk (j : Fin (Benes.size b)) : key j < 2^d := by unfold key; split <;> omega
  obtain ⟨Q,hq,orb⟩ := orbit lib hd bound c h
  obtain ⟨R,hr,_,values⟩ := doubling lib hd cap (hq.constants c) orb key hk (depth b)
  let f := fun i => (rounds (orbitOf g i) key (depth b)).value
  have fit : Fits d f := roundFits _ _ hk _
  obtain ⟨S,hs,_,bits⟩ := lib.compare R f (fun i j => f i ((inputs b).mate j)) hd cap
    ((hq.trans hr).constants c) values (fun j => values _) fit (fun i j => fit i _)
  exact ⟨S,((hq.trans hr).trans hs).mono (by exact le_of_eq (by ring)),
    fun j => bits (real j)⟩

omit lib hd bound in
private theorem child_val (p : GroupN b) (laneBit : Bool) (j : Fin (count b laneBit)) :
    (child p laneBit j).val =
      (p ((input_good p).bank.symm (lane laneBit j))).val / 2 := by
  exact (output_good p).pair _

def levelCost (C d b : ℕ) := b * (14*C*d^4)

theorem controls (big : 2 ≤ b) (c : P.Constants) (h : P.Perm g) :
    ∃ Q, P.Grows Q (levelCost C d b) ∧ Q.Colors (fun i => input (g i)) ∧
      Q.Colors (fun i => output (g i)) ∧ Q.Perm (fun i => upperChild (g i)) ∧
      Q.Perm (fun i => lowerChild (g i)) := by
  have cap : b ≤ 2^d := by omega
  obtain ⟨Q,hq,colors⟩ := color lib hd bound c h
  have cq := hq.constants c
  let flags := fun i j => (input (g i) j).toNat
  have fit : Fits d flags := by
    intro i j
    unfold flags
    cases input (g i) j <;> simp
    omega
  obtain ⟨R,hr,outputs⟩ := lib.join Q g (fun _ => 1) flags hd cap cq
    (hq.perm h) (cq.perm 1) (colors.asNum cq) fit
  let σ := fun i => (input_good (g i)).bank
  have bank : Q.Perm σ := fun j => (colors j).num cq (j.val/2)
  have cr := hr.constants cq
  obtain ⟨S,hs,children⟩ := lib.join R σ (fun _ => 1) (fun i j => (g i j).val)
    hd cap cr (hr.perm bank) (cr.perm 1) ((hq.trans hr).perm h) (permFits cap g)
  have both (l : Bool) : S.Perm (fun i => child (g i) l) := by
    intro j
    simp only [child_val]
    exact (children (lane l j)).half
  have out : R.Colors (fun i => output (g i)) := fun j => File.Number.bool (outputs j)
  refine ⟨S,((hq.trans hr).trans hs).mono ?_,(hr.trans hs).colors colors,hs.colors out,
    both false,both true⟩
  have dep : depth b ≤ d := Nat.clog_le_of_le_pow bound
  have size : Benes.size b ≤ 2*b := by unfold Benes.size; omega
  have rounds : 3*depth b+3 ≤ 6*d := by omega
  unfold quoteCost levelCost
  calc
    _ ≤ 6*d * (2*b * (C*d^3)) + b*(C*d^3)*d + b*(C*d^3)*d := by
      exact Nat.add_le_add (Nat.add_le_add
        (Nat.mul_le_mul rounds (Nat.mul_le_mul_right _ size))
        (Nat.le_mul_of_pos_right _ hd)) (Nat.le_mul_of_pos_right _ hd)
    _ = _ := by ring

end Fourier.Staircase.Bisection.Controls
