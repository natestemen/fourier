import Fourier.SecondaryPrepared

/-!
# The two banks of consecutive secondary chunk carriers

Their actual widths are rounded separately from the two hit counts.
The destination carriers are the same consecutive chunks on the
other side of the cut. The stable permutation intertwines the
complete actions of the two banks, including partial final chunks.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary.Chunks
open Young Young.Cut.Panel Contents.Reading.Bank Carrier.Circuit Equiv Benes

abbrev Key (j : ℕ) := Bool × Fin j

def keys (j : ℕ) : List (Key j) :=
  (List.finRange j).map (Prod.mk false) ++ (List.finRange j).map (Prod.mk true)

variable {N j : ℕ} (P : Plan N) (v : ℕ)

@[simp] theorem keys_length : (keys j).length = 2*j := by simp [keys,two_mul]

theorem member (i : Key j) : i ∈ keys j := by
  obtain ⟨d,c⟩ := i
  cases d <;> simp [keys]

theorem unique (j : ℕ) : (keys j).Nodup := by
  have inj (d : Bool) : Function.Injective (Prod.mk (β := Fin j) d) :=
    fun _ _ h => congrArg Prod.snd h
  rw [keys,List.nodup_append]
  exact ⟨(List.nodup_finRange _).map (inj false),(List.nodup_finRange _).map (inj true),by simp⟩

def amount (i : Key j) := size (sideSize P i.1) v i.2.val

def base (out d : Bool) :=
  if out then (if d then P.a else P.a + P.y) else (if d then P.b else P.a)

def offset (out : Bool) (i : Key j) :=
  base P out i.1 + min (sideSize P i.1) (i.2.val*v)

theorem stop (out : Bool) (i : Key j) :
    offset P v out i + amount P v i =
      base P out i.1 + min (sideSize P i.1) ((i.2.val+1)*v) := by
  rw [offset,amount,Nat.add_assoc,next]

theorem fit (out : Bool) (i : Key j) : offset P v out i + amount P v i ≤ N := by
  rw [stop]
  have := P.ab
  have := P.bc
  have := P.fit
  unfold base sideSize Plan.x Plan.y
  split_ifs <;> omega

theorem location (i : Key j) (k : Fin (amount P v i)) (a : Fin N)
    (e : a.val = offset P v false i + k.val) :
    (P.perm a).val = offset P v true i + k.val := by
  have end' := stop P v false i
  have low : offset P v false i ≤ a.val := by omega
  have high : a.val < offset P v false i + amount P v i := by omega
  rw [end'] at high
  rw [Plan.at_slot]
  have := P.ab
  have := P.bc
  cases d : i.1 <;> simp [offset,base,sideSize,Plan.x,Plan.y,d] at e high low ⊢ <;>
    split_ifs <;> omega

theorem apart {i l : Key j} (ne : i ≠ l) :
    offset P v false i + amount P v i ≤ offset P v false l ∨
    offset P v false l + amount P v l ≤ offset P v false i := by
  rw [stop,stop]
  by_cases same : i.1 = l.1
  · have h : i.2 ≠ l.2 := fun e => ne (Prod.ext same e)
    unfold offset
    rw [same]
    rcases lt_or_gt_of_ne h with lt|gt
    · exact .inl (Nat.add_le_add_left (min_le_min_left _ (Nat.mul_le_mul_right _ lt)) _)
    · exact .inr (Nat.add_le_add_left (min_le_min_left _ (Nat.mul_le_mul_right _ gt)) _)
  · have := P.ab
    unfold offset base sideSize Plan.x Plan.y
    cases a : i.1 <;> cases b : l.1 <;> simp [a,b] at same ⊢ <;> omega

theorem before_commute {a b n m : ℕ} (f : a+n ≤ N) (g : b+m ≤ N) (ord : a+n ≤ b)
    (p : GroupN n) (q : GroupN m) :
    Commute (Benes.put a f p) (Benes.put b g q) := by
  apply Equiv.ext
  intro i
  rw [Perm.mul_apply,Perm.mul_apply]
  by_cases before : i.val < b
  · rw [put_outside g _ _ (Or.inl before)]
    have h : (Benes.put a f p i).val < b := by
      by_cases out : i.val < a ∨ a+n ≤ i.val
      · rwa [put_outside f _ _ out]
      · exact (put_bounds f p i (by omega) (by omega)).2.trans_le ord
    rw [put_outside g _ _ (Or.inl h)]
  · rw [put_outside f _ i (by omega)]
    have h : b ≤ (Benes.put b g q i).val := by
      by_cases out : i.val < b ∨ b+m ≤ i.val
      · rw [put_outside g _ _ out];omega
      · exact (put_bounds g q i (by omega) (by omega)).1
    rw [put_outside f _ _ (Or.inr (ord.trans h))]

variable {X : Type} (D : Action N X)

def family (out : Bool) : Family (amount (j := j) P v) X :=
  fun i g => D (Benes.put _ (fit P v out i) g)

variable {D}

theorem laws (law : Law D) (out : Bool) (i : Key j) : Law (family P v D out i) :=
  law.restrict _

theorem independent (law : Law D) : Independent (family (j := j) P v D false) := by
  intro i l ne p q z
  unfold family
  rw [law.mul,law.mul]
  rcases apart P v ne with h|h
  · rw [(before_commute _ _ h p q).eq]
  · rw [(before_commute _ _ h q p).eq]

theorem across (law : Law D) (i : Key j) :
    Across (family P v D false i) (family P v D true i) (D P.perm).toLinearMap := by
  intro g z
  change D _ (D _ z) = D _ (D _ z)
  rw [law.mul,law.mul,put_natural _ _ P.perm (fun a k e => location P v i k a e)]

end Fourier.Secondary.Chunks
