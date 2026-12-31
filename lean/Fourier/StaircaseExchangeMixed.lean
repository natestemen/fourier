import Fourier.StaircaseExchangeCapacity
import Fourier.StaircaseWeightArea

/-!
# The number of ribbon cells in the actual mixed jobs

Only pairs of actual pieces contribute. Each job with opposite signs
has one rectangular cell per pair of entries of its two operands.
Same-sign jobs are charged separately through their virtual cuts.
-/

namespace Fourier.Staircase.Exchange.Mixed
open Contents Secondary
open Young.Cut.Panel (Plan)

variable {N v j : ℕ} {P : Plan N} (A : Shapes P v j) (z : ℕ)

def runs (d : Bool) (xs : List Slot) := (word A z d xs).length

theorem runs_append (d : Bool) (xs ys : List Slot) :
    runs A z d (xs ++ ys) = runs A z d xs + runs A z d ys := by
  simp [runs,word]

def cells (t : Job) :=
  if t.virtual then 0 else
    runs A z t.left t.xs * runs A z t.right t.ys

theorem physical_grid {t : Job} (mixed : ¬t.virtual) :
    cells A z t = ((t.operands A z).entries false).length *
      ((t.operands A z).entries true).length :=
  if_neg mixed

def cost (js : List Job) := (js.map (cells A z)).sum

theorem cost_append (js ks : List Job) :
    cost A z (js ++ ks) = cost A z js + cost A z ks := by simp [cost]

theorem cost_shift (p : List Slot) (js : List Job) :
    cost A z (shift p js) = cost A z js := by
  rw [cost,shift,List.map_map]; rfl

theorem cost_back (js : List Job) :
    cost A z (back js) = cost A z js := by
  have eq : cells A z ∘ Job.flip = cells A z := by
    funext t
    obtain ⟨p,x,y,l,r⟩ := t
    cases l <;> cases r <;> simp [cells,Job.virtual,Job.flip,Nat.mul_comm]
  rw [cost,back,List.map_map,eq,List.map_reverse,List.sum_reverse]; rfl

def amount (X : Side) (d : Bool) (t : Bin) := runs A z d (X t)

def total (f : Bin → ℕ) (bs : List Bin) := (bs.map f).sum

theorem total_cons (f : Bin → ℕ) (t : Bin) (bs : List Bin) :
    total f (t::bs) = f t + total f bs := by simp [total]

theorem total_append (f : Bin → ℕ) (bs cs : List Bin) :
    total f (bs++cs) = total f bs + total f cs := by simp [total]

theorem runs_keys (X : Side) (d : Bool) (bs : List Bin) :
    runs A z d (atKeys X bs) = total (amount A z X d) bs := by
  induction bs with
  | nil => rfl
  | cons t bs ih =>
    rw [atKeys,List.flatMap_cons,runs_append,← atKeys,ih,total_cons];rfl

def triangle (f g : Bin → ℕ) : List Bin → ℕ
  | [] => 0
  | t::bs => total f bs * g t + triangle f g bs

def diagonal (f g : Bin → ℕ) : List Bin → ℕ
  | [] => 0
  | t::bs => (if t.left == t.right then 0 else f t * g t) + diagonal f g bs

theorem triangle_snoc (f g : Bin → ℕ) (bs : List Bin) (t : Bin) :
    triangle f g (bs ++ [t]) = triangle f g bs + f t * total g bs := by
  induction bs with
  | nil => simp [triangle,total]
  | cons a bs ih =>
    rw [List.cons_append,triangle,triangle,total_append,ih,total_cons g]
    rw [show total f [t] = f t by simp [total]]
    ring

theorem diagonal_snoc (f g : Bin → ℕ) (bs : List Bin) (t : Bin) (same : t.left = t.right) :
    diagonal f g (bs ++ [t]) = diagonal f g bs := by
  induction bs with
  | nil => simp [diagonal,same]
  | cons a bs ih => rw [List.cons_append,diagonal,ih,diagonal]

theorem strict_cost (p xs ys : List Slot) :
    cost A z (strict p xs ys) = runs A z true xs * runs A z false ys := by
  unfold strict
  split
  next h =>
    rcases h with rfl|rfl <;> simp [cost,runs,word]
  · simp [cost,cells,Job.virtual]

theorem merge_cost (X Y : Side) (bs : List Bin) :
    cost A z (merge X Y bs) = triangle (amount A z X true) (amount A z Y false) bs := by
  induction bs with
  | nil => rfl
  | cons t bs ih =>
    rw [merge,cost_append,strict_cost,runs_keys,cost_shift,ih,triangle]; rfl

def MixedTies (bs : List Bin) :=
  ∀ t ∈ bs, t.left = t.right ∨ t.left = false ∧ t.right = true

theorem ties_cost (X Y : Side) (bs : List Bin) (style : MixedTies bs) :
    cost A z (ties X Y bs) = diagonal (amount A z Y true) (amount A z X false) bs := by
  induction bs with
  | nil => rfl
  | cons t bs ih =>
    rw [ties,cost,List.map_cons,List.sum_cons,← cost,cost_shift,
      ih (fun i hi => style i (List.mem_cons_of_mem _ hi)),diagonal]
    rcases style t List.mem_cons_self with eq|⟨l,r⟩
    · simp [cells,Job.virtual,eq]
    · simp [cells,Job.virtual,l,r,amount,Nat.mul_comm]

theorem middle_ties (ks : List ℕ) : MixedTies (ks.map middle) := by
  intro t ht
  obtain ⟨i,_,rfl⟩ := List.mem_map.mp ht
  exact .inr ⟨rfl,rfl⟩

theorem primary_ties (v z s : ℕ) : MixedTies (primary v z s) := by
  intro t ht
  rw [primary,List.mem_append,List.mem_cons,List.mem_singleton] at ht
  rcases ht with (rfl|h)|rfl
  · exact .inl rfl
  · exact middle_ties _ _ h
  · exact .inl rfl

end Fourier.Staircase.Exchange.Mixed
